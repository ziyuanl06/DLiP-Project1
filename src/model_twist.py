"""Live RatingNet (notebooks/2_twist.ipynb, Section 4): a rating estimate after every ply.

Two variants, chosen by CONFIG["model"]["sequence_model"] ("lstm" if missing):
    2a  build_lstm_model         unidirectional LSTM (Section 4.1)
    2b  build_transformer_model  causal Transformer (Section 4.2)
build_model(cfg) picks one. Both share the CNN + clock input and the head of the replication,
so they differ only in the sequence model.

2a, LSTM: the same network as model_rep.build_model (notebooks/1_replication.ipynb, Section 5),
with two changes:
    - unidirectional LSTMs (CONFIG["model"]["bidirectional"] = False): the output at ply t only
      depends on plies 0..t, so it can be used live, during a game
    - no TakeAtLength: the head runs on every ply -> output (B, T, 2) instead of (B, 2)

Everything else (CNN, clock, mask, LSTM stack, head) is imported from model_rep, so the
replication's tested layers and Keras registrations are reused, not copied.

2b, causal Transformer: the LSTM stack replaced by
    Dense(d_model) -> + learned position embedding -> n_layers pre-norm Transformer blocks
    -> LayerNorm.
    Each block: x + Dropout(MultiHeadAttention(LayerNorm(x))), then x + Dropout(FFN(LayerNorm(x))),
    FFN = Dense(ff_dim, GELU) -> Dense(d_model). The attention gets a causal mask (ply t only
    attends to plies 0..t) and the padding mask (padded plies are never attended to).
    Settings in CONFIG["model"]["transformer"]: d_model, n_layers, n_heads, ff_dim, dropout
    (the attention / residual dropout; the CNN and head keep CONFIG["training"]["dropout"]).

Usage:
    model = build_model(CONFIG)
    model.summary()                       # 543,554 parameters (2a)
    y_hat = model(x)                      # x = one batch from load_data_live.LiveGameDataset -> (B, T, 2)
    model_rep.layer_table(model)          # layer table, as for the replication

Input: the batch format of load_data.py (unchanged).
Output: (B, T, 2) float32, standardized (White, Black) rating after each ply. Padded plies
    (t >= lengths) get an output too; the masked loss (Section 4.3) ignores them.
    In Elo: load_data.denormalize_ratings(y_hat, norm).
"""
import keras
from keras import layers, ops

from model_rep import l2_regularizer, build_cnn, encode_moves, LengthsToMask, lstm_stack, head, layer_table


def build_model(cfg, name=None):
    """2a or 2b, by CONFIG["model"]["sequence_model"]: "lstm" (default) or "transformer"."""
    kind = cfg["model"].get("sequence_model", "lstm")
    if kind == "lstm":
        return build_lstm_model(cfg, name=name or "ratingnet_live")
    if kind == "transformer":
        return build_transformer_model(cfg, name=name or "ratingnet_transformer")
    raise ValueError(f"unknown sequence_model {kind!r}")


def build_lstm_model(cfg, name="ratingnet_live"):
    """Live RatingNet with random initial weights, settings from CONFIG.

    Args:
        cfg: the full CONFIG (uses cfg["model"] and cfg["training"]["dropout" / "weight_decay"]).
            cfg["model"]["bidirectional"] must be False.
        name: model name.

    Returns:
        keras.Model, inputs {"boards", "clocks", "lengths"}, output (B, T, 2).
        543,554 parameters: the same weights as the unidirectional replication model.
    """
    assert not cfg["model"]["bidirectional"], "a twist model must be unidirectional"
    m_cfg = cfg["model"]
    dropout = cfg["training"]["dropout"]
    reg = l2_regularizer(cfg)

    boards = keras.Input((None, 8, 8, 12), name="boards")
    clocks = keras.Input((None, 1), name="clocks")
    lengths = keras.Input((), dtype="int32", name="lengths")

    h = encode_moves(boards, clocks, build_cnn(m_cfg, reg), dropout)   # (B, T, 257)
    mask = LengthsToMask()(lengths, boards)                             # (B, T)
    h = lstm_stack(h, mask, m_cfg, reg)                                 # (B, T, 64)
    out = head(h, m_cfg, dropout, reg)                                  # (B, T, 2)

    return keras.Model({"boards": boards, "clocks": clocks, "lengths": lengths}, out, name=name)


# --- 2b: causal Transformer ----------------------------------------------------------------

@keras.saving.register_keras_serializable(package="model_twist")
class PositionEmbedding(layers.Layer):
    """Adds a learned embedding of the ply number: h[b, t] + E[t], E of shape (max_len, d_model).

    Without it, attention does not know the order of the moves. Learned (not sinusoidal):
    the games are at most max_moves (100) plies long, so every position is seen in training.
    """

    def __init__(self, max_len, regularizer=None, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.regularizer = keras.regularizers.get(regularizer)

    def build(self, input_shape):
        self.embeddings = self.add_weight(shape=(self.max_len, input_shape[-1]), name="embeddings",
                                          initializer=keras.initializers.RandomNormal(stddev=0.02),
                                          regularizer=self.regularizer)

    def call(self, h):
        T = ops.shape(h)[1]
        return h + self.embeddings[None, :T, :]

    def get_config(self):
        return {**super().get_config(), "max_len": self.max_len,
                "regularizer": keras.regularizers.serialize(self.regularizer)}


def transformer_block(h, mask, t_cfg, regularizer=None, name="block"):
    """One pre-norm Transformer block with causal self-attention.

    Args:
        h: Keras tensor (B, T, d_model).
        mask: Keras tensor (B, T), bool, from LengthsToMask (True = real ply).
        t_cfg: CONFIG["model"]["transformer"] (d_model, n_heads, ff_dim, dropout).
        regularizer: output of l2_regularizer(), or None.

    Returns:
        Keras tensor (B, T, d_model).
        Parameters (d_model 64, ff_dim 256): LayerNorms 2 x 128, attention 16,640, FFN 33,088.
    """
    d, drop = t_cfg["d_model"], t_cfg["dropout"]
    reg = dict(kernel_regularizer=regularizer, bias_regularizer=regularizer)
    ln = dict(epsilon=1e-5, gamma_regularizer=regularizer, beta_regularizer=regularizer)

    # Attention: query_mask / value_mask = padding, use_causal_mask = only plies 0..t.
    # A padded query row still sees the real plies before it, so there is no all-masked row.
    a = layers.LayerNormalization(name=f"{name}_ln1", **ln)(h)
    a = layers.MultiHeadAttention(t_cfg["n_heads"], key_dim=d // t_cfg["n_heads"], dropout=drop,
                                  name=f"{name}_attn", **reg)(
        a, a, query_mask=mask, value_mask=mask, use_causal_mask=True)
    h = layers.Add()([h, layers.Dropout(drop)(a)])

    f = layers.LayerNormalization(name=f"{name}_ln2", **ln)(h)
    f = layers.Dense(t_cfg["ff_dim"], activation="gelu", name=f"{name}_ff1", **reg)(f)
    f = layers.Dense(d, name=f"{name}_ff2", **reg)(f)
    return layers.Add()([h, layers.Dropout(drop)(f)])


def build_transformer_model(cfg, name="ratingnet_transformer"):
    """2b: causal Transformer with random initial weights, settings from CONFIG.

    Args:
        cfg: the full CONFIG (uses cfg["model"] incl. cfg["model"]["transformer"], and
            cfg["training"]["dropout" / "weight_decay"]).
        name: model name.

    Returns:
        keras.Model, inputs {"boards", "clocks", "lengths"}, output (B, T, 2), the same
        interface as 2a. With d_model 64, 3 layers, 4 heads, ff_dim 256: 568,066 parameters
        (CNN 392,928, projection 16,512, positions 6,400, blocks 3 x 49,984, final LN 128,
        head 2,146), 4.5 % more than 2a (543,554).
    """
    m_cfg, t_cfg = cfg["model"], cfg["model"]["transformer"]
    assert t_cfg["d_model"] % t_cfg["n_heads"] == 0, "d_model must be divisible by n_heads"
    dropout = cfg["training"]["dropout"]
    reg = l2_regularizer(cfg)

    boards = keras.Input((None, 8, 8, 12), name="boards")
    clocks = keras.Input((None, 1), name="clocks")
    lengths = keras.Input((), dtype="int32", name="lengths")

    h = encode_moves(boards, clocks, build_cnn(m_cfg, reg), dropout)    # (B, T, 257), as 2a
    mask = LengthsToMask()(lengths, boards)                              # (B, T)
    h = layers.Dense(t_cfg["d_model"], name="proj",
                     kernel_regularizer=reg, bias_regularizer=reg)(h)    # (B, T, d_model)
    h = PositionEmbedding(m_cfg["max_moves"], regularizer=reg, name="positions")(h)
    h = layers.Dropout(t_cfg["dropout"])(h)
    for i in range(t_cfg["n_layers"]):
        h = transformer_block(h, mask, t_cfg, reg, name=f"block{i}")
    h = layers.LayerNormalization(epsilon=1e-5, name="ln_final",
                                  gamma_regularizer=reg, beta_regularizer=reg)(h)
    out = head(h, m_cfg, dropout, reg)                                   # (B, T, 2), as 2a

    return keras.Model({"boards": boards, "clocks": clocks, "lengths": lengths}, out, name=name)

"""Live RatingNet (notebooks/2_twist.ipynb, Section 4): a rating estimate after every ply.

The same network as model_rep.build_model (notebooks/1_replication.ipynb, Section 5), with two
changes:
    - unidirectional LSTMs (CONFIG["model"]["bidirectional"] = False): the output at ply t only
      depends on plies 0..t, so it can be used live, during a game
    - no TakeAtLength: the head runs on every ply -> output (B, T, 2) instead of (B, 2)

Everything else (CNN, clock, mask, LSTM stack, head) is imported from model_rep, so the
replication's tested layers and Keras registrations are reused, not copied.

Usage:
    model = build_model(CONFIG)
    model.summary()                       # 543,554 parameters
    y_hat = model(x)                      # x = one batch from load_data_live.LiveGameDataset -> (B, T, 2)
    model_rep.layer_table(model)          # layer table, as for the replication

Input: the batch format of load_data.py (unchanged).
Output: (B, T, 2) float32, standardized (White, Black) rating after each ply. Padded plies
    (t >= lengths) get an output too; the masked loss (Section 4.3) ignores them.
    In Elo: load_data.denormalize_ratings(y_hat, norm).
"""
import keras

from model_rep import l2_regularizer, build_cnn, encode_moves, LengthsToMask, lstm_stack, head, layer_table


def build_model(cfg, name="ratingnet_live"):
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

"""RatingNet in Keras (notebooks/1_replication.ipynb, Section 5).

A translation of ChessEloPredictor in ratingnet/src/chess_rating_net.py (the source of truth),
with the settings of the original main(). Architecture table: notebook Section 2.1.
Keras settings that differ from the defaults: notebook Section 2.5.

Steps (one function or layer each):
    l2_regularizer      L2 = weight_decay / 2 on every weight
    build_cnn       5a  CNN for one board: 4 x (Conv, BN, LeakyReLU), AvgPool after the first three
    encode_moves    5b  CNN on every ply (TimeDistributed), Dropout, add the clock -> 257 per ply
    LengthsToMask   5c  layer: lengths (B,) -> mask (B, T)
    lstm_stack      5c  3 x Bidirectional LSTM, each given the mask explicitly
    TakeAtLength    5d  layer: output at position lengths - 1 of every game
    head            5e  Dense 32, LeakyReLU, Dropout, Dense 2
    build_model         5a-5e put together, settings from CONFIG

Usage:
    model = build_model(CONFIG)
    model.summary()                       # 759,618 parameters
    y_hat = model(x)                      # x = one batch from load_data.GameDataset -> (B, 2)

Input: the batch format of load_data.py (notebook Section 4):
    x = {"boards":  (B, T, 8, 8, 12) float32
         "clocks":  (B, T, 1)        float32   (all 0 for the no-clock model; same network)
         "lengths": (B,)             int32}
Output: (B, 2) float32, standardized (White, Black) rating at each game's last real ply.
    In Elo: load_data.denormalize_ratings(y_hat, norm).

Parameters (Keras counts the BN running statistics, PyTorch does not; Section 2.5):
    CNN 392,928 | LSTMs 164,864 / 98,816 / 98,816 | head 4,128 + 66
    Total 759,618 (PyTorch: 760,194). Unidirectional: 543,554.

Design notes:
    - Padding: the mask is built from `lengths` and passed to every LSTM layer with mask=...
      Not Masking(0.0): after BatchNorm an empty padded board is not 0. And Keras 3.16 loses
      the mask between stacked LSTMs, so it is never left to Keras (Section 2.4).
    - Output at lengths - 1, not at the last time step: every LSTM keeps return_sequences=True,
      and TakeAtLength picks each game's last real ply (Section 2.1, "Why lengths - 1").
    - Order of 5d and 5e: the original applies the head to every ply and then picks lengths - 1.
      The head works on each ply separately, so picking first gives the same result, cheaper.
    - The custom layers are registered with keras.saving.register_keras_serializable, so
      checkpoints (best.keras) load again with keras.models.load_model.

Tested (notebook Section 5.2): parameter counts as above; output (B, 2); the same game alone
and inside a batch padded to 100 plies gives the same prediction; save / load gives identical
predictions.
"""
import keras
from keras import layers, ops

# PyTorch defaults, translated to Keras (notebook Section 2.5). Fixed: part of the architecture.
BN_EPSILON = 1e-5     # PyTorch BatchNorm eps (Keras default 1e-3)
BN_MOMENTUM = 0.9     # = 1 - PyTorch momentum 0.1 (Keras default 0.99)
LEAKY_SLOPE = 0.01    # PyTorch leaky_relu default (Keras default 0.3)


# --- Regularization ------------------------------------------------------------------------

def l2_regularizer(cfg):
    """L2 regularizer equivalent to PyTorch's Adam(weight_decay=wd) (notebook Section 2.5).

    PyTorch adds wd * w to every gradient. A Keras L2(l) adds l * sum(w**2) to the loss, whose
    gradient is 2 * l * w, so l = wd / 2. It goes on every weight, as in PyTorch: conv / dense
    kernels and biases, BN gamma and beta, LSTM kernel, recurrent kernel and bias.

    Args:
        cfg: the full CONFIG (uses cfg["training"]["weight_decay"]).

    Returns:
        keras.regularizers.L2(weight_decay / 2), or None if weight_decay is 0 / None.
    """
    wd = cfg["training"]["weight_decay"]
    if not wd:
        return None
    return keras.regularizers.L2(wd / 2)


# --- 5a CNN for one board ------------------------------------------------------------------

def build_cnn(cfg, regularizer=None):
    """CNN that encodes one board (8, 8, 12) into 256 features.

    4 blocks with conv_filters * (1, 2, 4, 8) = 32, 64, 128, 256 filters, each
    Conv2D 3x3 (padding "same") -> BatchNormalization -> LeakyReLU, plus AveragePooling2D(2)
    after blocks 1-3 (8x8 -> 4x4 -> 2x2 -> 1x1). Then Flatten -> (256,).

    Args:
        cfg: CONFIG["model"] (uses conv_filters).
        regularizer: output of l2_regularizer(), or None.

    Returns:
        keras.Sequential named "cnn", layers conv1..conv4 and bn1..bn4.
        392,928 parameters (conv 3,488 / 18,496 / 73,856 / 295,168, BN 128 / 256 / 512 / 1,024).
    """
    cnn = keras.Sequential(name="cnn")
    cnn.add(keras.Input(shape=(8, 8, 12)))

    f = cfg["conv_filters"]
    for i, filters in enumerate([f, 2 * f, 4 * f, 8 * f]):
        cnn.add(layers.Conv2D(filters, kernel_size=3, padding="same", name=f"conv{i + 1}",
                              kernel_regularizer=regularizer, bias_regularizer=regularizer))
        cnn.add(layers.BatchNormalization(epsilon=BN_EPSILON, momentum=BN_MOMENTUM, name=f"bn{i + 1}",
                                          gamma_regularizer=regularizer, beta_regularizer=regularizer))
        cnn.add(layers.LeakyReLU(negative_slope=LEAKY_SLOPE))
        if i < 3:
            cnn.add(layers.AveragePooling2D(2))

    cnn.add(layers.Flatten())
    return cnn


# --- 5b CNN on every ply + clock -----------------------------------------------------------

def encode_moves(boards, clocks, cnn, dropout):
    """Apply the CNN to every ply, then Dropout, then add the clock.

    The dropout comes before the concatenation, as in the original, so the clock is never
    dropped. Order: CNN features first, then the clock (feature 256 = clock).

    Args:
        boards: Keras tensor (B, T, 8, 8, 12).
        clocks: Keras tensor (B, T, 1).
        cnn: output of build_cnn().
        dropout: CONFIG["training"]["dropout"] (0.5).

    Returns:
        Keras tensor (B, T, 257). No new parameters. The TimeDistributed layer is named
        "cnn_per_ply", so the CNN can be found with model.get_layer("cnn_per_ply").layer.
    """
    h = layers.TimeDistributed(cnn, name="cnn_per_ply")(boards)
    h = layers.Dropout(dropout)(h)
    return layers.Concatenate()([h, clocks])


# --- 5c Mask and LSTMs ---------------------------------------------------------------------

@keras.saving.register_keras_serializable(package="model_rep")
class LengthsToMask(layers.Layer):
    """lengths (B,) + a sequence (B, T, ...) -> boolean mask (B, T), mask[b, t] = t < lengths[b].

    T is taken from the sequence, so the mask always matches the padded length of the batch.
    Example: lengths [3, 1], T = 4 -> [[T, T, T, F], [T, F, F, F]].
    """

    def call(self, lengths, sequence):
        T = ops.shape(sequence)[1]
        positions = ops.arange(T, dtype="int32")[None, :]           # (1, T)
        lengths = ops.expand_dims(ops.cast(lengths, "int32"), 1)    # (B, 1)
        return positions < lengths                                  # (B, T)


def lstm_stack(h, mask, cfg, regularizer=None):
    """lstm_layers stacked LSTMs (bidirectional or not), all with return_sequences=True.

    The mask is passed explicitly to every layer. Bidirectional concatenates
    (forward, backward), like PyTorch.

    Args:
        h: Keras tensor (B, T, 257).
        mask: Keras tensor (B, T), bool, from LengthsToMask.
        cfg: CONFIG["model"] (uses lstm_layers, lstm_h, bidirectional).
        regularizer: output of l2_regularizer(), or None.

    Returns:
        Keras tensor (B, T, 128) if bidirectional, else (B, T, 64).
        Parameters 164,864 / 98,816 / 98,816 (bidirectional), 82,432 / 33,024 / 33,024 (not).
    """
    for i in range(cfg["lstm_layers"]):
        lstm = layers.LSTM(cfg["lstm_h"], return_sequences=True, name=f"lstm{i}",
                           kernel_regularizer=regularizer,
                           recurrent_regularizer=regularizer,
                           bias_regularizer=regularizer)
        if cfg["bidirectional"]:
            h = layers.Bidirectional(lstm, name=f"bilstm{i}")(h, mask=mask)
        else:
            h = lstm(h, mask=mask)
    return h


# --- 5d Output at the last real ply --------------------------------------------------------

@keras.saving.register_keras_serializable(package="model_rep")
class TakeAtLength(layers.Layer):
    """(B, T, F) + lengths (B,) -> (B, F): the features at position lengths - 1 of each game.

    Same as y[torch.arange(B), lengths - 1] in the original.
    Example: sequence arange(24).reshape(2, 4, 3), lengths [3, 1] -> [[6, 7, 8], [12, 13, 14]].
    """

    def call(self, sequence, lengths):
        idx = ops.cast(lengths, "int32") - 1                        # (B,)
        idx = ops.reshape(idx, (-1, 1, 1))                          # (B, 1, 1)
        picked = ops.take_along_axis(sequence, idx, axis=1)         # (B, 1, F)
        return ops.squeeze(picked, axis=1)                          # (B, F)


# --- 5e Head -------------------------------------------------------------------------------

def head(h, cfg, dropout, regularizer=None):
    """Dense(fc1_h) -> LeakyReLU -> Dropout -> Dense(2), no activation on the output.

    Args:
        h: Keras tensor (B, 128) (or (B, 64) unidirectional), from TakeAtLength.
        cfg: CONFIG["model"] (uses fc1_h).
        dropout: CONFIG["training"]["dropout"] (0.5).
        regularizer: output of l2_regularizer(), or None.

    Returns:
        Keras tensor (B, 2): standardized (White, Black) rating.
        Parameters fc1 4,128 + fc2 66 (bidirectional), 2,080 + 66 (unidirectional).
    """
    h = layers.Dense(cfg["fc1_h"], name="fc1",
                     kernel_regularizer=regularizer, bias_regularizer=regularizer)(h)
    h = layers.LeakyReLU(negative_slope=LEAKY_SLOPE)(h)
    h = layers.Dropout(dropout)(h)
    return layers.Dense(2, name="fc2",
                        kernel_regularizer=regularizer, bias_regularizer=regularizer)(h)


# --- Whole model ---------------------------------------------------------------------------

def build_model(cfg, name="ratingnet"):
    """RatingNet with random initial weights, settings from CONFIG.

    Inputs are named after the keys of the batch dict, so model(x) and model.fit(dataset)
    match the arrays by name. The no-clock model is the same network; only its input clocks
    are 0 (load_data, use_clock=False). Not compiled: optimizer, loss and callbacks are set
    in Section 6.

    Args:
        cfg: the full CONFIG (uses cfg["model"] and cfg["training"]["dropout" / "weight_decay"]).
        name: model name.

    Returns:
        keras.Model, inputs {"boards", "clocks", "lengths"}, output (B, 2).
        759,618 parameters (bidirectional), 543,554 (unidirectional).
    """
    m_cfg = cfg["model"]
    dropout = cfg["training"]["dropout"]
    reg = l2_regularizer(cfg)

    boards = keras.Input((None, 8, 8, 12), name="boards")
    clocks = keras.Input((None, 1), name="clocks")
    lengths = keras.Input((), dtype="int32", name="lengths")

    h = encode_moves(boards, clocks, build_cnn(m_cfg, reg), dropout)   # 5a + 5b: (B, T, 257)
    mask = LengthsToMask()(lengths, boards)                             # 5c: (B, T)
    h = lstm_stack(h, mask, m_cfg, reg)                                 # 5c: (B, T, 128)
    h = TakeAtLength()(h, lengths)                                      # 5d: (B, 128)
    out = head(h, m_cfg, dropout, reg)                                  # 5e: (B, 2)

    return keras.Model({"boards": boards, "clocks": clocks, "lengths": lengths}, out, name=name)


# --- Layer table ---------------------------------------------------------------------------

def layer_table(model):
    """All layers of the model in one table, with the CNN inside TimeDistributed opened up.

    model.summary() shows the CNN as a single TimeDistributed row; here each of its layers gets
    its own row, with the time axis added to the shape. B = batch, T = plies in the batch.

    Args:
        model: output of build_model().

    Returns:
        pandas DataFrame with columns Layer, Type, Output shape, Params, and a total row.
    """
    import pandas as pd

    def shape(s, time_axis=False):
        dims = ["B"] + (["T"] if time_axis else []) + ["T" if d is None else str(d) for d in s[1:]]
        return "(" + ", ".join(dims) + ("," if len(dims) == 1 else "") + ")"

    rows = []
    for layer in model.layers:
        if isinstance(layer, layers.TimeDistributed):
            for inner in layer.layer.layers:          # the CNN, applied to every ply
                rows.append([f"{layer.name} / {inner.name}", type(inner).__name__,
                             shape(inner.output.shape, time_axis=True), inner.count_params()])
        else:
            rows.append([layer.name, type(layer).__name__, shape(layer.output.shape),
                         layer.count_params()])
    table = pd.DataFrame(rows, columns=["Layer", "Type", "Output shape", "Params"])
    total = pd.DataFrame([["Total", "", "", table["Params"].sum()]], columns=table.columns)
    return pd.concat([table, total], ignore_index=True)

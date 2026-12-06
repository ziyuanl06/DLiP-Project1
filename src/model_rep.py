"""RatingNet in Keras (notebooks/1_replication.ipynb, Section 5).

A translation of ChessEloPredictor in ratingnet/src/chess_rating_net.py (the source of truth),
with the settings of the original main(). Architecture table: notebook Section 2.1.
Keras settings that differ from the defaults: notebook Section 2.5.

Steps (one function or layer each, Section 5a-5e):
    l2_regularizer      L2 = weight_decay / 2 on every weight (Section 2.5, training notes)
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
    The Keras Input names must be exactly these keys.
Output: (B, 2) float32, standardized (White, Black) rating at each game's last real ply.
    In Elo: load_data.denormalize_ratings(y_hat, norm).

Expected parameter counts (checklist, from Section 2.1; Keras counts BN running stats):
    5a  conv1 3,488 + bn 128 | conv2 18,496 + 256 | conv3 73,856 + 512 | conv4 295,168 + 1,024
        CNN total 392,928
    5b  0
    5c  bidirectional: 164,864 / 98,816 / 98,816   (total 362,496)
        unidirectional: 82,432 / 33,024 / 33,024    (total 148,480)
    5d  0
    5e  bidirectional: Dense 4,128 + Dense 66       unidirectional: 2,080 + 66
    Total: 759,618 (bidirectional, PyTorch: 760,194, Section 2.5) / 543,554 (unidirectional)

Two traps (see Section 2.4):
    - The mask must come from `lengths` and be passed to every LSTM layer with mask=...
      Not Masking(0.0): after BatchNorm an empty padded board is not 0. And don't rely on
      Keras passing the mask from one LSTM to the next.
    - The output must be taken at lengths - 1, not at the last time step T - 1. Taking T - 1
      still runs, but gives wrong predictions for every game shorter than the longest in its
      batch. The last LSTM keeps return_sequences=True (Section 2.1, "Why lengths - 1").

Order of 5d and 5e: the original applies the head to every ply and then picks lengths - 1.
The head works on each ply separately, so picking first gives the same result and is cheaper.

Custom layers are registered with keras.saving.register_keras_serializable, so that
checkpoints (best.keras) load again with keras.models.load_model.
"""
import keras
from keras import layers, ops


# --- Regularization ---------------------------------------------------------------

def l2_regularizer(cfg):
    """L2 regularizer equivalent to PyTorch's Adam(weight_decay=wd) (notebook Section 2.5).

    PyTorch adds wd * w to every gradient. A Keras L2(l) adds l * sum(w**2) to the loss, whose
    gradient is 2 * l * w, so l = wd / 2. It goes on EVERY weight, as in PyTorch: conv / dense
    kernels and biases, BN gamma and beta, LSTM kernel, recurrent kernel and bias.

    Args:
        cfg: the full CONFIG (uses cfg["training"]["weight_decay"]).

    Returns:
        keras.regularizers.L2(weight_decay / 2), or None if weight_decay is 0 / None.

    Check: l2_regularizer(CONFIG).get_config() -> {"l2": 5e-06}.
    """
    # TODO
    raise NotImplementedError


# --- 5a CNN for one board -----------------------------------------------------------

def build_cnn(cfg, regularizer=None):
    """CNN that encodes one board (8, 8, 12) into 256 features.

    For each of the 4 blocks, filters = conv_filters * (1, 2, 4, 8) = 32, 64, 128, 256:
        Conv2D(filters, 3, padding="same")
        BatchNormalization(epsilon=1e-5, momentum=0.9)
        LeakyReLU(negative_slope=0.01)
        AveragePooling2D(2)            only after blocks 1-3: 8x8 -> 4x4 -> 2x2 -> 1x1
    then Flatten -> (256,).

    Give the layers names (conv1..conv4, bn1..bn4), so they can be found by name later.
    Pass `regularizer` to kernel / bias (Conv2D) and gamma / beta (BN).

    Args:
        cfg: CONFIG["model"] (uses conv_filters).
        regularizer: output of l2_regularizer(), or None.

    Returns:
        keras.Sequential, input (8, 8, 12), output (256,).

    Check: cnn.output_shape == (None, 256); cnn.count_params() == 392,928
    (conv 3,488 / 18,496 / 73,856 / 295,168, BN 128 / 256 / 512 / 1,024).
    """
    # TODO
    raise NotImplementedError


# --- 5b CNN on every ply + clock -----------------------------------------------------

def encode_moves(boards, clocks, cnn, dropout):
    """Apply the CNN to every ply and add the clock.

    TimeDistributed(cnn) -> Dropout(dropout) -> Concatenate with clocks.
    Order of the concatenation: CNN features first, then the clock (feature 256 = clock).

    Args:
        boards: Keras tensor (B, T, 8, 8, 12).
        clocks: Keras tensor (B, T, 1).
        cnn: output of build_cnn().
        dropout: CONFIG["training"]["dropout"] (0.5).

    Returns:
        Keras tensor (B, T, 257).

    Check: output shape (None, None, 257); no new parameters.
    """
    # TODO
    raise NotImplementedError


# --- 5c Mask and LSTMs ----------------------------------------------------------------

@keras.saving.register_keras_serializable(package="model_rep")
class LengthsToMask(layers.Layer):
    """lengths (B,) + a sequence (B, T, ...) -> boolean mask (B, T).

    mask[b, t] = t < lengths[b]. T is taken from the sequence, so the mask always matches
    the padded length of the batch.

    Check: lengths [3, 1], T = 4 -> [[T, T, T, F], [T, F, F, F]].
    """

    def call(self, lengths, sequence):
        # TODO: T = ops.shape(sequence)[1]; compare ops.arange(T) with lengths
        raise NotImplementedError


def lstm_stack(h, mask, cfg, regularizer=None):
    """lstm_layers stacked LSTMs (bidirectional or not), all with return_sequences=True.

    For each layer i:
        lstm = LSTM(lstm_h, return_sequences=True, + regularizer on kernel / recurrent / bias)
        h = Bidirectional(lstm, name=f"bilstm{i}")(h, mask=mask)    if bidirectional
        h = lstm(h, mask=mask)  (name f"lstm{i}")                     otherwise
    The mask is passed explicitly to EVERY layer (Keras 3.16 loses it between layers).
    Bidirectional concatenates (forward, backward), like PyTorch.

    Args:
        h: Keras tensor (B, T, 257).
        mask: Keras tensor (B, T), bool, from LengthsToMask.
        cfg: CONFIG["model"] (uses lstm_layers, lstm_h, bidirectional).
        regularizer: output of l2_regularizer(), or None.

    Returns:
        Keras tensor (B, T, 128) if bidirectional, else (B, T, 64).

    Check: parameters 164,864 / 98,816 / 98,816 (bidirectional);
    82,432 / 33,024 / 33,024 (unidirectional).
    """
    # TODO
    raise NotImplementedError


# --- 5d Output at the last real ply -----------------------------------------------------

@keras.saving.register_keras_serializable(package="model_rep")
class TakeAtLength(layers.Layer):
    """(B, T, F) + lengths (B,) -> (B, F): the features at position lengths - 1 of each game.

    Same as y[torch.arange(B), lengths - 1] in the original.
    Hint: ops.take_along_axis with indices of shape (B, 1, 1), then drop axis 1.

    Check: sequence = ops.arange(2*4*1).reshape(2, 4, 1), lengths [3, 1] -> [[2], [4]].
    """

    def call(self, sequence, lengths):
        # TODO
        raise NotImplementedError


# --- 5e Head ---------------------------------------------------------------------------

def head(h, cfg, dropout, regularizer=None):
    """Dense(fc1_h) -> LeakyReLU(0.01) -> Dropout(dropout) -> Dense(2).

    Names fc1 and fc2, as in the original. Regularizer on kernel and bias.

    Args:
        h: Keras tensor (B, 128) (or (B, 64) unidirectional), from TakeAtLength.
        cfg: CONFIG["model"] (uses fc1_h).
        dropout: CONFIG["training"]["dropout"] (0.5).
        regularizer: output of l2_regularizer(), or None.

    Returns:
        Keras tensor (B, 2): standardized (White, Black) rating.

    Check: parameters 4,128 + 66 (bidirectional), 2,080 + 66 (unidirectional).
    """
    # TODO
    raise NotImplementedError


# --- Whole model -------------------------------------------------------------------------

def build_model(cfg, name="ratingnet"):
    """RatingNet with random initial weights, settings from CONFIG.

    Inputs named "boards", "clocks", "lengths" (the keys of the batch dict):
        keras.Input((None, 8, 8, 12), name="boards")
        keras.Input((None, 1), name="clocks")
        keras.Input((), dtype="int32", name="lengths")
    Then: 5a build_cnn -> 5b encode_moves -> 5c LengthsToMask + lstm_stack
          -> 5d TakeAtLength -> 5e head.

    The no-clock model is the same network; only its input clocks are 0 (load_data,
    use_clock=False). So CONFIG["model"]["clock"] is not used here.

    Not compiled here: optimizer, loss (MAE in Elo) and callbacks belong to Section 6.

    Args:
        cfg: the full CONFIG (uses cfg["model"] and cfg["training"]["dropout" / "weight_decay"]).
        name: model name.

    Returns:
        keras.Model, inputs {"boards", "clocks", "lengths"}, output (B, 2).

    Checks (notebook Section 5.2):
        - model.count_params() == 759,618 (bidirectional) / 543,554 (unidirectional)
        - one batch from GameDataset -> output shape (B, 2)
        - padding has no effect: the same game alone and padded in a longer batch
          gives the same prediction (training=False)
        - overfits ~200 games: loss close to 0
    """
    # TODO
    raise NotImplementedError

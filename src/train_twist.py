"""Training of the twist model (notebooks/2_twist.ipynb, Sections 4.3 and 5).

The replication (train_rep) computes the MAE at each game's last ply. The twist model predicts
at every ply, so here the MAE is averaged over all real plies; padded plies do not count.
Everything else (optimizer, L2 on the layers, callbacks) is the same as in train_rep.

Steps:
    masked_elo_mae         loss value: MAE in Elo over all real plies of a batch
    last_ply_elo_abs_error per-game error at the last real ply (the replication's number)
    MaskedEloMAE           the loss, as a Keras Loss                -> "loss" / "val_loss"
    MaskedEloMAEMetric     the same as a metric, exact over an epoch -> "mae_elo_average"
    LastPlyEloMAEMetric    MAE at the last real ply, as a metric     -> "mae_elo_last"
    compile_model          Adam as in train_rep, loss and metrics from CONFIG
    new_run_dir            <runs_dir>/<twist_name>_<datetime>/checkpoints/
    train                  one run (new or resumed), as train_rep.train with the twist model and data
    main                   command line, for the full run on the GPU (Section 5.3)

Command line (same options as train_rep.py, without --no-clock: the twist is clock only):
    python src/train_twist.py --config notebooks/config/twist_twist_lstm_v1.json [--trial]
        [--epochs N] [--workers N] [--data-dir DIR] [--runs-dir DIR]
    python src/train_twist.py --resume RUN_DIR [--workers N] [--data-dir DIR]

Target format (load_data_live): y_true (B, T, 3) = standardized (White, Black) rating at every
ply + mask (1 = real ply, 0 = padding). Prediction (model_twist): y_pred (B, T, 2).
"""
import argparse
import datetime
import json
from pathlib import Path

import keras
from keras import ops

import load_data_twist
import model_twist
import run_utils
import train_rep
from compact_data import load_compact

# Reused unchanged from the replication
load_config = train_rep.load_config          # CONFIG from notebooks/config/*.json
load_split_ids = train_rep.load_split_ids    # game IDs per split (+ trial subset)
EpochTimer = train_rep.EpochTimer            # seconds per epoch in history.csv


# --- Errors ---------------------------------------------------------------------------------

def _split(y_true):
    """(B, T, 3) -> ratings (B, T, 2), mask (B, T)."""
    return y_true[..., :2], y_true[..., 2]


def ply_elo_abs_error(y_true, y_pred, rating_std):
    """Error in Elo at every ply, averaged over (White, Black), padding set to 0 -> (B, T)."""
    ratings, mask = _split(y_true)
    return rating_std * ops.mean(ops.abs(ratings - y_pred), axis=-1) * mask


def masked_elo_mae(y_true, y_pred, rating_std):
    """MAE in Elo over all real plies of the batch, every ply weighted equally -> scalar.

    Sum of the errors at the real plies / number of real plies. Not averaged per game first, so
    a game of 80 plies counts 80 times, one of 20 plies 20 times (Section 1, decision).

    Example: rating_std 423, one game, errors 1 and 3 (standardized) at its 2 real plies and
    any value at the padding -> 423 * (1 + 3) / 2 = 846.
    """
    _, mask = _split(y_true)
    total = ops.sum(ply_elo_abs_error(y_true, y_pred, rating_std))
    return total / ops.maximum(ops.sum(mask), 1.0)


def last_ply_elo_abs_error(y_true, y_pred, rating_std):
    """Error in Elo at each game's last real ply (lengths - 1) -> (B,).

    The same number as the replication's mae_elo, so the two models can be compared there.
    A game has at least one real ply.

    The last real ply is where the mask goes from 1 to 0: last[t] = mask[t] - mask[t + 1]
    (mask[T] = 0). Picking it with a 0/1 vector instead of an index (take_along_axis) gives the
    same number and compiles with XLA, which Keras uses for 2b on a GPU (2b full run, 2026-12-11).
    """
    _, mask = _split(y_true)
    next_mask = ops.concatenate([mask[:, 1:], ops.zeros_like(mask[:, :1])], axis=1)
    last = mask - next_mask                                              # (B, T), 1 at lengths - 1
    return ops.sum(ply_elo_abs_error(y_true, y_pred, rating_std) * last, axis=1)


# --- Loss and metrics -----------------------------------------------------------------------

@keras.saving.register_keras_serializable(package="train_twist")
class MaskedEloMAE(keras.losses.Loss):
    """Loss: masked_elo_mae. Returns one value per batch (already averaged over the real plies).

    Args:
        rating_std: CONFIG["model"]["normalization"]["ratings_std"] (423).
    """

    def __init__(self, rating_std, name="masked_elo_mae", **kwargs):
        super().__init__(name=name, **kwargs)
        self.rating_std = rating_std

    def call(self, y_true, y_pred):
        return masked_elo_mae(y_true, y_pred, self.rating_std)

    def get_config(self):
        return {**super().get_config(), "rating_std": self.rating_std}


@keras.saving.register_keras_serializable(package="train_twist")
class MaskedEloMAEMetric(keras.metrics.Metric):
    """MAE in Elo over all real plies of an epoch -> "mae_elo_average" / "val_mae_elo_average".

    Keeps the sum of errors and the number of real plies over all batches, so the epoch value is
    exact. (A mean of per-batch MAEs, as MeanMetricWrapper would give, weights a batch of short
    games as much as a batch of long ones.) No L2 penalty, unlike loss / val_loss.
    """

    def __init__(self, rating_std, name="mae_elo_average", dtype=None):
        super().__init__(name=name, dtype=dtype)
        self.rating_std = rating_std
        self.total = self.add_variable(shape=(), initializer="zeros", name="total")
        self.count = self.add_variable(shape=(), initializer="zeros", name="count")

    def update_state(self, y_true, y_pred, sample_weight=None):
        _, mask = _split(y_true)
        self.total.assign_add(ops.cast(ops.sum(ply_elo_abs_error(y_true, y_pred, self.rating_std)), self.dtype))
        self.count.assign_add(ops.cast(ops.sum(mask), self.dtype))

    def result(self):
        return self.total / ops.maximum(self.count, 1.0)

    def reset_state(self):
        self.total.assign(0.0)
        self.count.assign(0.0)

    def get_config(self):
        return {"rating_std": self.rating_std, "name": self.name, "dtype": self.dtype}


@keras.saving.register_keras_serializable(package="train_twist")
class LastPlyEloMAEMetric(keras.metrics.MeanMetricWrapper):
    """MAE in Elo at each game's last real ply, averaged over the games of an epoch
    -> "mae_elo_last" / "val_mae_elo_last". Comparable with the replication's val_mae_elo."""

    def __init__(self, rating_std, name="mae_elo_last", dtype=None):
        super().__init__(fn=last_ply_elo_abs_error, name=name, dtype=dtype, rating_std=rating_std)
        self.rating_std = rating_std

    def get_config(self):
        return {"rating_std": self.rating_std, "name": self.name, "dtype": self.dtype}


LOSSES = {"mae_average": MaskedEloMAE}
METRICS = {"mae_elo_average": MaskedEloMAEMetric, "mae_elo_last": LastPlyEloMAEMetric}


# --- Compile --------------------------------------------------------------------------------

def compile_model(model, cfg):
    """Compile as train_rep.compile_model (Adam, epsilon 1e-8, L2 on the layers), but with the
    per-ply loss and metrics.

    Args:
        model: output of model_twist.build_model().
        cfg: the full CONFIG. Uses cfg["training"]["loss"] ("mae_average"),
            cfg["validation"]["monitor"] ("val_mae_elo_average") and
            cfg["validation"]["log_metrics"] (a name or a list of names, e.g. "mae_elo_last").

    Returns:
        the same model, compiled.
    """
    rating_std = cfg["model"]["normalization"]["ratings_std"]
    val = cfg["validation"]

    log = val.get("log_metrics") or []
    log = [log] if isinstance(log, str) else list(log)
    names = [val["monitor"].removeprefix("val_")] + [n for n in log if n != val["monitor"].removeprefix("val_")]

    # Optimizer exactly as in train_rep.compile_model: Adam, PyTorch's epsilon 1e-8, no
    # weight_decay (the L2 penalty is on the layers, model_rep.l2_regularizer)
    optimizer = keras.optimizers.Adam(learning_rate=cfg["training"]["learning_rate"], epsilon=1e-8)
    # jit_compile: Keras's default ("auto") uses XLA on a GPU when every layer supports it:
    # for 2b (Transformer, ≈ 8x faster per step on the H200), not for 2a (LSTM). XLA does not
    # change the model's math.
    model.compile(optimizer=optimizer,
                  loss=LOSSES[cfg["training"]["loss"]](rating_std),
                  metrics=[METRICS[n](rating_std) for n in names])
    return model


# --- Training -------------------------------------------------------------------------------

def new_run_dir(cfg):
    """Create a new run folder <runs_dir>/<twist_name>_<datetime>/checkpoints/.

    As train_rep.new_run_dir, but named after cfg["twist_name"]. Raises FileExistsError if the
    folder exists (two runs started in the same second), so two runs never share a folder.

    Returns:
        Path of the run folder.
    """
    dt = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(cfg["output"]["runs_dir"]) / f"{cfg['twist_name']}_{dt}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
    return run_dir


def train(cfg, data, split_ids, run_dir=None, resume=False, **dataset_kwargs):
    """Train the twist model: as train_rep.train, with model_twist, load_data_live and the
    per-ply loss. The clock setting comes from cfg["model"]["clock"] (the twist is clock only).

    Args:
        cfg: the full CONFIG.
        data: output of compact_data.load_compact().
        split_ids: {"train": ids, "val": ids, ...} ("test" is not used here).
        run_dir: run folder (must contain checkpoints/); default cfg["output"]["run_dir"].
        resume: True to continue a stopped run in run_dir from checkpoints/last.keras (weights
            and optimizer state) and its history.csv (epoch count, stopping-rule state).
        **dataset_kwargs: passed to load_data_live.make_datasets, e.g. workers=4.

    Returns:
        (model, history). The model is the one after the last epoch; the best one (lowest
        cfg["validation"]["monitor"]) is run_dir / "checkpoints" / "best.keras".
    """
    run_dir = Path(run_dir or cfg["output"]["run_dir"])
    use_clock = cfg["model"]["clock"]

    # Stopping-rule state of a stopped run (reads history.csv; monitor from the config)
    state = train_rep.resume_state(run_dir, cfg) if resume else None

    # 1. Seed: when resuming, a different seed per restart epoch, so the games are not shuffled
    #    in the same order as in epoch 1 again
    keras.utils.set_random_seed(cfg["seed"] + (state["initial_epoch"] if state else 0))

    # 2. Model: new, or the stopped run's last model (the loss and metric classes of this
    #    module are registered, so load_model finds them)
    if state:
        model = keras.models.load_model(run_dir / "checkpoints" / "last.keras")
        print(f"Resuming after epoch {state['initial_epoch']}: best {state['best']:.2f}, "
              f"LR waiting {state['lr_wait']}, early stopping waiting {state['es_wait']}", flush=True)
    else:
        model = compile_model(model_twist.build_model(cfg), cfg)

    # 3. Datasets with per-ply targets (train and val only)
    datasets = load_data_twist.make_datasets(data, {"train": split_ids["train"], "val": split_ids["val"]},
                                            cfg, use_clock, **dataset_kwargs)

    # 4. Save the config of this run; a resumed run keeps its config and notes the restart
    if state:
        with open(run_dir / "resumes.txt", "a") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} resumed after epoch "
                    f"{state['initial_epoch']}: {state}\n")
    else:
        with open(run_dir / "config.json", "w") as f:
            json.dump(cfg, f, indent=2, default=str)

    # 5. Callbacks (monitor = cfg["validation"]["monitor"]): EpochTimer first
    callbacks = [EpochTimer()] + run_utils.make_callbacks(run_dir, cfg, resume=state)

    # 6. Train
    history = model.fit(datasets["train"], validation_data=datasets["val"],
                        epochs=cfg["training"]["epochs"], callbacks=callbacks,
                        initial_epoch=state["initial_epoch"] if state else 0)
    return model, history


# --- Command line ---------------------------------------------------------------------------

def main():
    """python src/train_twist.py --config PATH [--trial] [--epochs N] [--workers N]
                                 [--data-dir DIR] [--runs-dir DIR]
       python src/train_twist.py --resume RUN_DIR [...]

    Loads the config, the compact data (mmap) and the split, makes a new run folder
    (<twist_name>_<datetime>) and calls train(). Prints the run folder at the start, so it can be
    written into the run log. --data-dir and --runs-dir replace the Mac paths in the config, so
    the same config file works on the GPU pod.
    """
    # 1. Command-line options
    parser = argparse.ArgumentParser(description="Train the live RatingNet (twist).")
    parser.add_argument("--config", help="CONFIG JSON from notebooks/config/ (not with --resume)")
    parser.add_argument("--trial", action="store_true", help="use CONFIG['trial_size'] games")
    parser.add_argument("--epochs", type=int, default=None, help="override the number of epochs")
    parser.add_argument("--workers", type=int, default=1, help="processes that build batches")
    parser.add_argument("--data-dir", default=None, help="override cfg['data']['compact_dir']")
    parser.add_argument("--runs-dir", default=None, help="override cfg['output']['runs_dir']")
    parser.add_argument("--resume", default=None, metavar="RUN_DIR",
                        help="continue a stopped run (its config.json, last.keras, history.csv)")
    args = parser.parse_args()

    # 2. Settings (a resumed run uses its own config.json)
    if args.resume:
        cfg = load_config(Path(args.resume) / "config.json")
    elif args.config:
        cfg = load_config(args.config)
    else:
        parser.error("--config is required (or --resume RUN_DIR)")
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.data_dir is not None:
        cfg["data"]["compact_dir"] = Path(args.data_dir)
    if args.runs_dir is not None:
        cfg["output"]["runs_dir"] = Path(args.runs_dir)

    # 3. Data and split
    data = load_compact(cfg["data"]["compact_dir"], mmap=True)
    split_ids = load_split_ids(cfg, trial=args.trial)

    # 4. Run folder: the stopped one, or a new one
    run_dir = Path(args.resume) if args.resume else new_run_dir(cfg)
    cfg["output"]["run_dir"] = run_dir
    print("Run folder:", run_dir, flush=True)

    # 5. Train
    train(cfg, data, split_ids, run_dir=run_dir, resume=bool(args.resume), workers=args.workers)


if __name__ == "__main__":
    main()

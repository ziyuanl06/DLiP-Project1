"""Training for the Keras replication (notebooks/1_replication.ipynb, Section 6).

The same code runs the trial in the notebook and the full runs from a terminal (Section 6.4),
so the trial tests exactly what the full runs will do.

Steps (one function or class each):
    EloMAE              6a  loss: MAE in Elo points (standardized error x rating std)
    EloMAEMetric        6a  the same as a metric, without the L2 penalty -> "mae_elo" / "val_mae_elo"
    compile_model       6a  Adam (as PyTorch's defaults), EloMAE loss, EloMAEMetric
    (overfit test)      6b  in the notebook: 200 games, no dropout / L2
    EpochTimer          6c  callback: seconds per epoch into the logs (-> history.csv, Section 6.3)
    new_run_dir         6c  <runs_dir>/<replication_name>_<datetime>/ with checkpoints/
    train               6c  build, compile, datasets, fit with the callbacks of run_utils
    load_config         6d  CONFIG from a JSON file (notebooks/config/...)
    load_split_ids      6d  train / val / test game IDs, optionally the trial subset
    main                6d  command line

Usage, notebook (trial run, Section 6.1):
    model, history = train_rep.train(CONFIG, data, split_ids, use_clock=True, run_dir=RUN_DIR)

Usage, terminal (full runs, Section 6.4), from the repo folder:
    KERAS_BACKEND=tensorflow caffeinate -i python src/train_rep.py \\
        --config notebooks/config/replication_replication_full.json        # clock model
    ... --no-clock                                                         # no-clock model
    ... --trial --epochs 1                                                 # quick test first
    python src/train_rep.py --help                                         # all options

Why a metric next to the loss: in Keras, loss and val_loss include the L2 penalties of all
layers (tested in Keras 3.8). The original reports and monitors the pure L1 loss. So the
callbacks monitor "val_mae_elo": CONFIG["validation"]["monitor"] = "val_mae_elo".

References (original, PyTorch, ratingnet/src/chess_rating_net.py):
    - main(): Adam(lr=1e-4, weight_decay=1e-5), nn.L1Loss, ReduceLROnPlateau(patience=5, factor=0.5)
    - train_one_epoch / validate: loss = L1(outputs * std + mean, targets * std + mean)

Tested (2026-12-06): loss and metric values by hand; save / load of both; untrained model on
2,000 val games 352 Elo vs. mean baseline 351; overfit test 307 -> 11 Elo on 200 games
(LR 3e-4, 300 epochs); 2-epoch run in the notebook and 1-epoch --trial run from a terminal
write config.json, history.csv (epoch_seconds, learning_rate, mae_elo, val_mae_elo),
tensorboard/ and checkpoints/best.keras + last.keras.
"""
import argparse
import datetime
import json
import time
from pathlib import Path

import keras
import pandas as pd
from keras import ops

import load_data
import model_rep
import run_utils
from compact_data import load_compact


# --- 6a Loss and metric -------------------------------------------------------------------

@keras.saving.register_keras_serializable(package="train_rep")
class EloMAE(keras.losses.Loss):
    """MAE in Elo points, from standardized targets and predictions.

    The original computes L1(outputs * std + mean, targets * std + mean). The mean cancels in
    the difference, so this is std * |y_pred - y_true|, averaged over White and Black (here)
    and over the batch (Keras's default reduction, "sum_over_batch_size").

    Args:
        rating_std: CONFIG["model"]["normalization"]["ratings_std"] (423).
        name: "elo_mae".

    get_config() includes rating_std, so a saved model (best.keras) loads again.
    Example: y_true [[0, 0]], y_pred [[1, -1]], rating_std 423 -> 423.0.
    """

    def __init__(self, rating_std, name="elo_mae", **kwargs):
        super().__init__(name=name, **kwargs)
        self.rating_std = rating_std

    def call(self, y_true, y_pred):
        return elo_abs_error(y_true, y_pred, self.rating_std)

    def get_config(self):
        config = super().get_config()
        config["rating_std"] = self.rating_std
        return config


@keras.saving.register_keras_serializable(package="train_rep")
class EloMAEMetric(keras.metrics.MeanMetricWrapper):
    """The same error as EloMAE, as a metric: logged as "mae_elo" and "val_mae_elo".

    Unlike loss / val_loss, a metric does not include the L2 penalty, so val_mae_elo is the
    number the original monitors and reports. MeanMetricWrapper averages
    elo_abs_error(y_true, y_pred, rating_std) over all batches of an epoch.

    Args:
        rating_std: CONFIG["model"]["normalization"]["ratings_std"] (423).
        name: "mae_elo".

    Example: errors 423 and 84.6 in two batches -> result() 253.8.
    """

    def __init__(self, rating_std, name="mae_elo", dtype=None):
        super().__init__(fn=elo_abs_error, name=name, dtype=dtype, rating_std=rating_std)
        self.rating_std = rating_std

    def get_config(self):
        return {"rating_std": self.rating_std, "name": self.name, "dtype": self.dtype}


def elo_abs_error(y_true, y_pred, rating_std):
    """Per-sample error in Elo: rating_std * mean |y_pred - y_true| over (White, Black) -> (B,)."""
    return rating_std * ops.mean(ops.abs(y_true - y_pred), axis=-1)


def compile_model(model, cfg):
    """Compile with the optimizer, loss and metric of the original (notebook Section 2.5).

    Adam with learning_rate from CONFIG and epsilon=1e-8 (PyTorch's default; Keras's is 1e-7;
    beta_1 / beta_2 are the same in both). No weight_decay: the L2 penalty is already on the
    layers (model_rep), as PyTorch's Adam(weight_decay) is L2, not decoupled.

    Args:
        model: output of model_rep.build_model().
        cfg: the full CONFIG.

    Returns:
        the same model, compiled with loss EloMAE and metrics [EloMAEMetric].
    """
    rating_std = cfg["model"]["normalization"]["ratings_std"]
    optimizer = keras.optimizers.Adam(learning_rate=cfg["training"]["learning_rate"], epsilon=1e-8)
    model.compile(optimizer=optimizer,
                  loss=EloMAE(rating_std),
                  metrics=[EloMAEMetric(rating_std)])
    return model


# --- 6c Training ---------------------------------------------------------------------------

class EpochTimer(keras.callbacks.Callback):
    """Adds "epoch_seconds" to the logs of every epoch, so CSVLogger writes it to history.csv.

    Must come before CSVLogger in the callback list: callbacks run in list order and share
    one logs dict. The first epoch includes building the TensorFlow graph (about 20-30 s).
    """

    def on_epoch_begin(self, epoch, logs=None):
        self.start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs["epoch_seconds"] = time.time() - self.start


def new_run_dir(cfg):
    """Create a new run folder <runs_dir>/<replication_name>_<datetime>/checkpoints/.

    Same layout as the notebook's RUN_DIR (Section 2.2). Used by main(); the notebook makes
    its own RUN_DIR in Section 2. Raises FileExistsError if the folder exists (two runs
    started in the same second), so two runs never share a folder.

    Args:
        cfg: the full CONFIG (uses cfg["output"]["runs_dir"], cfg["replication_name"]).

    Returns:
        Path of the run folder.
    """
    dt = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")       # e.g. 2026-12-06_17-30-00
    run_dir = Path(cfg["output"]["runs_dir"]) / f"{cfg['replication_name']}_{dt}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
    return run_dir


def resume_state(run_dir, cfg):
    """State of a stopped run, rebuilt from its history.csv, to continue it (--resume).

    Replays the rules of ReduceLROnPlateau (Keras default min_delta 1e-4, no cooldown) and
    EarlyStopping (min_delta from the config) over the finished epochs.

    Returns:
        dict with initial_epoch (number of finished epochs), best (lowest monitored value, for
        best.keras), lr_best / lr_wait and es_best / es_wait (the two callbacks' state).
    """
    val = cfg["validation"]
    history = pd.read_csv(Path(run_dir) / "history.csv")
    values = history[val["monitor"]].to_numpy()
    lr_best, lr_wait = float("inf"), 0
    es_best, es_wait = None, 0
    es_delta = val["early_stopping"]["min_delta"] if val.get("early_stopping") else 0.0
    for v in values:
        if v < lr_best - 1e-4:
            lr_best, lr_wait = v, 0
        else:
            lr_wait += 1
            if lr_wait >= val["lr_schedule"]["patience"]:
                lr_wait = 0                                # the learning rate was reduced here
        es_wait += 1
        if es_best is None or v + es_delta < es_best:     # at least min_delta better (Keras flips its sign)
            es_best, es_wait = v, 0
    return {"initial_epoch": len(values), "best": float(values.min()),
            "lr_best": float(lr_best), "lr_wait": lr_wait,
            "es_best": None if es_best is None else float(es_best), "es_wait": es_wait}


def train(cfg, data, split_ids, use_clock=True, run_dir=None, resume=False, **dataset_kwargs):
    """Train one model from scratch: the trial (notebook) and the full runs (main) use this.

    Args:
        cfg: the full CONFIG.
        data: output of compact_data.load_compact().
        split_ids: {"train": ids, "val": ids, ...} ("test" is not used here).
        use_clock: False for the no-clock model (clocks all 0).
        run_dir: run folder (must contain checkpoints/); default cfg["output"]["run_dir"].
        resume: True to continue a stopped run in run_dir from checkpoints/last.keras (weights
            and optimizer state) and its history.csv (epoch count, stopping-rule state).
        **dataset_kwargs: passed to make_datasets, e.g. workers=4.

    Returns:
        (model, history). The model is the one after the last epoch; the best one is
        run_dir / "checkpoints" / "best.keras".
    """
    run_dir = Path(run_dir or cfg["output"]["run_dir"])

    state = resume_state(run_dir, cfg) if resume else None

    # 1. Seed: same random start on both machines. When resuming, a different seed per restart
    #    epoch, so the training games are not shuffled in the same order as in epoch 1 again.
    keras.utils.set_random_seed(cfg["seed"] + (state["initial_epoch"] if state else 0))

    # 2. Model: new, or the stopped run's last model (weights and optimizer state)
    if state:
        model = keras.models.load_model(run_dir / "checkpoints" / "last.keras")
        print(f"Resuming after epoch {state['initial_epoch']}: best {state['best']:.2f}, "
              f"LR waiting {state['lr_wait']}, early stopping waiting {state['es_wait']}", flush=True)
    else:
        model = compile_model(model_rep.build_model(cfg), cfg)

    # 3. Datasets (train and val only)
    datasets = load_data.make_datasets(data, {"train": split_ids["train"], "val": split_ids["val"]},
                                       cfg, use_clock, **dataset_kwargs)

    # 4. Save the config of this run (with use_clock, so you can see later which model it was);
    #    a resumed run keeps its config and notes the restart
    if state:
        with open(run_dir / "resumes.txt", "a") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} resumed after epoch "
                    f"{state['initial_epoch']}: {state}\n")
    else:
        with open(run_dir / "config.json", "w") as f:
            json.dump({**cfg, "use_clock": use_clock}, f, indent=2, default=str)

    # 5. Callbacks: EpochTimer first
    callbacks = [EpochTimer()] + run_utils.make_callbacks(run_dir, cfg, resume=state)

    # 6. Train
    history = model.fit(datasets["train"], validation_data=datasets["val"],
                        epochs=cfg["training"]["epochs"], callbacks=callbacks,
                        initial_epoch=state["initial_epoch"] if state else 0)
    return model, history


# --- 6d Command line -----------------------------------------------------------------------

def load_config(path):
    """CONFIG from a JSON file written by the notebook (notebooks/config/replication_<name>.json).

    JSON stores paths as text; the ones in cfg["data"] and cfg["output"] become Path objects again.

    Args:
        path: path of the JSON file.

    Returns:
        the CONFIG dict.
    """
    with open(path) as f:
        cfg = json.load(f)
    for key in ["compact_dir", "src_dir"]:
        cfg["data"][key] = Path(cfg["data"][key])
    for key in ["runs_dir", "results_dir", "run_dir"]:
        cfg["output"][key] = Path(cfg["output"][key])
    return cfg


def load_split_ids(cfg, trial=False):
    """Game IDs per split from split_assignments.parquet, as in notebook Section 3.

    Args:
        cfg: the full CONFIG (uses cfg["data"]["compact_dir"], cfg["data"]["split_file"],
             cfg["trial_size"]).
        trial: if True, take the first cfg["trial_size"][split] IDs of each split
               (None = all), the same subset as the notebook's trial run.

    Returns:
        {"train": ids, "val": ids, "test": ids}; full split 864,000 / 216,000 / 120,000.
    """
    split = pd.read_parquet(Path(cfg["data"]["compact_dir"]) / cfg["data"]["split_file"])
    ids = {}
    for name in ["train", "val", "test"]:
        ids[name] = split.loc[split["split"] == name, "game_id"].to_numpy()
        if trial:
            n = cfg["trial_size"][name]                # None = all games
            ids[name] = ids[name][:n]
    return ids


def main():
    """python src/train_rep.py --config PATH [--no-clock] [--trial] [--epochs N] [--workers N]
                               [--data-dir DIR] [--runs-dir DIR]

    Loads the config, the compact data (mmap) and the split, makes a new run folder
    (<replication_name>_clock_<datetime> or ..._noclock_...) and calls train(). Prints the run
    folder at the start, so it can be written into the run log (6.4).

    --data-dir and --runs-dir replace the Mac paths in the config, so the same config file
    works on the GPU pod (Linux), e.g. --data-dir ~/data/compact_games.
    """
    # 1. Read the command-line options
    parser = argparse.ArgumentParser(description="Train RatingNet (Keras replication).")
    parser.add_argument("--config", help="CONFIG JSON from notebooks/config/ (not with --resume)")
    parser.add_argument("--no-clock", action="store_true", help="no-clock model (all clocks 0)")
    parser.add_argument("--trial", action="store_true", help="use CONFIG['trial_size'] games")
    parser.add_argument("--epochs", type=int, default=None, help="override the number of epochs")
    parser.add_argument("--workers", type=int, default=1, help="processes that build batches")
    parser.add_argument("--data-dir", default=None, help="override cfg['data']['compact_dir']")
    parser.add_argument("--runs-dir", default=None, help="override cfg['output']['runs_dir']")
    parser.add_argument("--resume", default=None, metavar="RUN_DIR",
                        help="continue a stopped run (its config.json, last.keras, history.csv)")
    args = parser.parse_args()

    # 2. Settings (a resumed run uses its own config.json, incl. clock / no-clock)
    if args.resume:
        cfg = load_config(Path(args.resume) / "config.json")
        use_clock = cfg.pop("use_clock")
    elif args.config:
        cfg = load_config(args.config)
        use_clock = not args.no_clock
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

    # 4. Run folder: the stopped one, or a new one (clock / no-clock in the name)
    if args.resume:
        run_dir = Path(args.resume)
    else:
        cfg["replication_name"] = f"{cfg['replication_name']}_{'clock' if use_clock else 'noclock'}"
        run_dir = new_run_dir(cfg)
    cfg["output"]["run_dir"] = run_dir
    print("Run folder:", run_dir, flush=True)

    # 5. Train
    train(cfg, data, split_ids, use_clock=use_clock, run_dir=run_dir, resume=bool(args.resume),
          workers=args.workers)


if __name__ == "__main__":
    main()

"""Output handling for a training run: callbacks, test predictions and metrics.

Used by notebooks/1_replication.ipynb and by the terminal training script, so that both
models (clock and no-clock) on both machines save their results in the same way.
See notebooks/1_replication.ipynb Section 2.2 for the folder layout.

All functions take the run's CONFIG dict as `cfg`.
"""
import json
import shutil
from pathlib import Path

import keras
import numpy as np
import pandas as pd

TIME_CATEGORIES = ["ultrabullet", "bullet", "blitz", "rapid", "classical"]


def time_category(time_control):
    """Lichess category from 'initial+increment' (estimated duration = initial + 40 * increment)."""
    initial, increment = map(int, time_control.split("+"))
    duration = initial + 40 * increment
    if duration < 29:
        return "ultrabullet"
    if duration < 179:
        return "bullet"
    if duration < 479:
        return "blitz"
    if duration < 1499:
        return "rapid"
    return "classical"


def _restore_after_reset(callback, **state):
    """Set callback attributes again after the callback's own on_train_begin() has reset them.

    Used when a run is resumed: ReduceLROnPlateau and EarlyStopping reset their "best" value and
    waiting counter at the start of fit(), so they would forget the epochs before the restart.
    """
    reset = callback.on_train_begin

    def on_train_begin(logs=None):
        reset(logs)
        for name, value in state.items():
            setattr(callback, name, value)

    callback.on_train_begin = on_train_begin
    return callback


def make_callbacks(run_dir, cfg, resume=None):
    """Keras callbacks that write checkpoints, history and TensorBoard logs into the run folder.

    resume: None for a new run; for a resumed run, the state from train_rep.resume_state()
    (best value so far and the waiting counters), so the stopping rule, the LR schedule and
    best.keras continue as if the run had not stopped, and history.csv is appended to.
    """
    run_dir = Path(run_dir or cfg["output"]["run_dir"])
    val = cfg["validation"]
    resume = resume or {}
    # Order matters: callbacks share one logs dict and run in list order. ReduceLROnPlateau adds
    # "learning_rate" (the rate used in this epoch, before any reduction), so it comes before
    # CSVLogger, which writes the logs to history.csv.
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor=val["monitor"], mode=val["mode"],
                                          patience=val["lr_schedule"]["patience"],
                                          factor=val["lr_schedule"]["factor"]),
        keras.callbacks.ModelCheckpoint(str(run_dir / "checkpoints" / "best.keras"),
                                        monitor=val["monitor"], mode=val["mode"],
                                        save_best_only=val["checkpoint"]["save_best_only"],
                                        initial_value_threshold=resume.get("best")),
        keras.callbacks.ModelCheckpoint(str(run_dir / "checkpoints" / "last.keras")),
        keras.callbacks.CSVLogger(str(run_dir / "history.csv"), append=bool(resume)),
        keras.callbacks.TensorBoard(log_dir=str(run_dir / "tensorboard")),
    ]
    if val.get("early_stopping"):
        callbacks.append(keras.callbacks.EarlyStopping(monitor=val["monitor"], mode=val["mode"],
                                                       **val["early_stopping"]))
    if resume:
        _restore_after_reset(callbacks[0], best=resume["lr_best"], wait=resume["lr_wait"])
        if val.get("early_stopping"):
            _restore_after_reset(callbacks[-1], best=resume["es_best"], wait=resume["es_wait"])
    return callbacks


def save_predictions(game_ids, y_true, y_pred, games, clock, run_dir, cfg):
    """Save one row per test game. y_true / y_pred: arrays of shape (n_games, 2) = (White, Black) in Elo.

    games: the games.parquet DataFrame; clock: True for the model with clock input, False without.
    Appends to an existing file, so the clock and no-clock runs can share one table.
    """
    run_dir = Path(run_dir or cfg["output"]["run_dir"])
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    meta = games.set_index("game_id").loc[game_ids, ["Time", "n_plies"]].reset_index()
    preds = meta.assign(
        time_category=meta["Time"].map(time_category),
        clock=clock,
        white_true=y_true[:, 0], black_true=y_true[:, 1],
        white_pred=y_pred[:, 0], black_pred=y_pred[:, 1],
    )
    path = run_dir / "test_predictions.parquet"
    if path.exists():
        old = pd.read_parquet(path)
        preds = pd.concat([old[old["clock"] != clock], preds], ignore_index=True)
    preds.to_parquet(path, index=False)
    print(f"Saved {len(preds):,} rows to {path}")
    return preds


def _errors(df):
    """MAE and MSE over both players (each game contributes a White and a Black error)."""
    err = np.concatenate([df["white_pred"] - df["white_true"], df["black_pred"] - df["black_true"]])
    return {"n_games": int(len(df)), "mae": float(np.mean(np.abs(err))), "mse": float(np.mean(err ** 2))}


def save_metrics(preds, run_dir, cfg):
    """Test MAE / MSE overall, per time category and per clock setting.

    Writes metrics.json to the run folder and copies it, with history.csv, to results/ (in git).
    """
    run_dir = Path(run_dir or cfg["output"]["run_dir"])
    metrics = {"run": run_dir.name, "by_clock": {}}
    for clock, part in preds.groupby("clock"):
        key = "clock" if clock else "no_clock"
        metrics["by_clock"][key] = {
            "overall": _errors(part),
            "by_time_category": {cat: _errors(part[part["time_category"] == cat])
                                 for cat in TIME_CATEGORIES if (part["time_category"] == cat).any()},
        }

    results_dir = Path(cfg["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    for folder in [run_dir, results_dir]:
        with open(folder / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
    if (run_dir / "history.csv").exists():
        shutil.copy(run_dir / "history.csv", results_dir / "history.csv")
    print("Saved metrics to", run_dir, "and", results_dir)
    return metrics

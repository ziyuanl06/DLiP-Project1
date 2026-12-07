"""Evaluation helpers for notebooks/1_replication.ipynb, Section 7.4 (error per move).

The rating estimate after t plies: the model gets only the first t plies of a game (a game
prefix), and its prediction for that prefix is the estimate "after ply t". The intermediate
outputs of one full-game prediction can't be used for this: in the bidirectional model, the
backward LSTM has already read the rest of the game at every position.

    prefix_predictions   predictions after every ply, for a list of games
    error_by_ply         MAE and mean signed error per ply from those predictions

Task 2 (2_twist.ipynb) uses error_by_ply too: a unidirectional model gives the same table
from one full-game pass per game.
"""
import numpy as np
import pandas as pd

import load_data
from run_utils import time_category


def prefix_predictions(model, data, game_ids, cfg, use_clock=True, batch_size=512, chunk_games=500):
    """Predicted and true ratings after every ply t = 1 ... length, for each game.

    Args:
        model: a trained model (model_rep.build_model), e.g. loaded from checkpoints/best.keras.
        data: output of compact_data.load_compact().
        game_ids: the games to use.
        cfg: the full CONFIG (max_moves, normalization).
        use_clock: False for the no-clock model (clocks all 0, as in training).
        batch_size: prefixes per model call.
        chunk_games: games loaded at a time (bounds memory: 500 games ≈ 100 MB of boards).

    Returns:
        DataFrame, one row per game and ply: game_id, ply, clock, white_pred, black_pred,
        white_true, black_true (Elo), n_plies (full length of the game, can be > max_moves),
        time_category. ply runs to min(n_plies, max_moves).

    Prefixes are sorted by length before batching, so a batch needs almost no padding.
    """
    norm = cfg["model"]["normalization"]
    games_meta = data["games"].set_index("game_id")
    parts = []
    for start in range(0, len(game_ids), chunk_games):
        chunk = game_ids[start:start + chunk_games]
        loaded = {gid: load_data.load_game(data, gid, cfg, use_clock) for gid in chunk}
        # all (game, t) pairs of the chunk, shortest prefixes first
        pairs = sorted(((len(b), gid, t) for gid, (b, _, _) in loaded.items()
                        for t in range(1, len(b) + 1)), key=lambda p: p[2])
        preds = []
        for b0 in range(0, len(pairs), batch_size):
            batch = pairs[b0:b0 + batch_size]
            x, _ = load_data.make_batch([(loaded[gid][0][:t], loaded[gid][1][:t], loaded[gid][2])
                                         for _, gid, t in batch])
            preds.append(model.predict_on_batch(x))
        y_pred = load_data.denormalize_ratings(np.concatenate(preds), norm)
        ids = np.array([gid for _, gid, _ in pairs])
        parts.append(pd.DataFrame({"game_id": ids, "ply": [t for _, _, t in pairs],
                                   "white_pred": y_pred[:, 0], "black_pred": y_pred[:, 1]}))
    df = pd.concat(parts, ignore_index=True)
    meta = games_meta.loc[df["game_id"], ["WhiteElo", "BlackElo", "n_plies", "Time"]].to_numpy()
    df["clock"] = use_clock
    df["white_true"] = meta[:, 0].astype(float)
    df["black_true"] = meta[:, 1].astype(float)
    df["n_plies"] = meta[:, 2].astype(int)
    df["time_category"] = [time_category(tc) for tc in meta[:, 3]]
    return df.sort_values(["game_id", "ply"], ignore_index=True)


def add_evals(df, data, clip=10.0):
    """Add the engine evaluation and the loss of the move at each ply to prefix_predictions output.

    data["evals"] holds one evaluation per ply, in pawns from White's point of view, after the
    ply (as stored by the authors' format_data.py: mates as +-200, the final ply as +-300 / 0).

    New columns:
        eval:      evaluation after ply t, clipped to +-clip pawns (so mates don't dominate);
                   NaN at the final ply of a game (its +-300 / 0 is the result, not an eval).
        mover:     "white" (odd plies) or "black" (even plies).
        move_loss: how much the move at ply t lost for the player who made it, in pawns, >= 0:
                   eval before - eval after for White, the reverse for Black; 0 if the move
                   kept or improved the evaluation. The eval before ply 1 is taken as 0.
                   NaN where an eval is missing (the final ply).
    """
    offsets = data["offsets"]
    rows = offsets[df["game_id"].to_numpy()] + df["ply"].to_numpy() - 1
    ev = np.clip(data["evals"][rows].astype(float), -clip, clip)
    is_last = df["ply"].to_numpy() == (offsets[df["game_id"].to_numpy() + 1] - offsets[df["game_id"].to_numpy()])
    ev[is_last] = np.nan
    df = df.assign(eval=ev, mover=np.where(df["ply"] % 2 == 1, "white", "black"))
    df = df.sort_values(["clock", "game_id", "ply"], ignore_index=True)
    before = df.groupby(["clock", "game_id"])["eval"].shift(1)
    before[df["ply"] == 1] = 0.0
    change = df["eval"] - before                                 # + = good for White
    loss = np.where(df["mover"] == "white", -change, change)
    return df.assign(move_loss=np.clip(loss, 0, None))


def error_by_ply(df, min_plies=None):
    """Errors per ply, over all players (White and Black together for the MAE).

    Args:
        df: prefix_predictions output (one model, or several: grouped by the clock column).
        min_plies: None = all games that reached the ply; e.g. 100 = only games with at least
            100 plies (a fixed group of games at every ply, so the curve is not driven by which
            games are still running).

    Returns:
        DataFrame with clock, ply, games, mae, bias_white, bias_black
        (bias = mean signed error, predicted - true).
    """
    if min_plies is not None:
        df = df[df["n_plies"] >= min_plies]
    err_w = df["white_pred"] - df["white_true"]
    err_b = df["black_pred"] - df["black_true"]
    tmp = df[["clock", "ply"]].assign(abs_err=(err_w.abs() + err_b.abs()) / 2,
                                      err_w=err_w, err_b=err_b)
    out = tmp.groupby(["clock", "ply"]).agg(games=("abs_err", "size"), mae=("abs_err", "mean"),
                                            bias_white=("err_w", "mean"), bias_black=("err_b", "mean"))
    return out.reset_index()

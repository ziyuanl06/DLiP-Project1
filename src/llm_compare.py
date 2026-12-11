"""Helpers for notebooks/3_llm_comparison.ipynb (task 3: our models vs. an LLM API).

    sample_test_games   fixed random subset of the test split, the same games for every model
    game_to_pgn         one game as PGN text: SAN moves, [%clk] comments, time control;
                        no names, no ratings, no result
"""
import chess
import numpy as np
import pandas as pd

from compact_data import game_slice
from run_utils import time_category


def sample_test_games(data, split, n, seed):
    """n random test games (sorted game_ids), drawn with a fixed seed.

    Args:
        data: output of compact_data.load_compact().
        split: split_assignments DataFrame (game_id, split).
        n: number of games.
        seed: random seed.
    """
    test_ids = np.sort(split.loc[split["split"] == "test", "game_id"].to_numpy())
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(test_ids, size=n, replace=False))


def _clk(seconds):
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def game_to_pgn(data, game_id, max_plies=None, clock=True):
    """One game as PGN text for the LLM.

    Args:
        data: output of compact_data.load_compact().
        game_id: the game.
        max_plies: keep only the first max_plies plies (None = whole game). Our models read at
            most 100 plies (max_moves), so the main comparison uses 100; smaller values give
            the truncated games of the live comparison.
        clock: add the [%clk h:mm:ss] comment after every move (remaining time of the player
            who just moved, as in Lichess PGNs).

    Left out on purpose: White/Black usernames, WhiteElo/BlackElo and the result (our models
    see none of them). The Result tag is "*" (unknown / unfinished).
    """
    row = data["games"].iloc[game_id]   # game_id = row index of games.parquet
    moves = row["moves"].split()
    clocks = np.asarray(data["clocks"][game_slice(data, game_id)])
    if max_plies is not None:
        moves = moves[:max_plies]
    board = chess.Board()
    tokens = []
    for i, uci in enumerate(moves):
        move = chess.Move.from_uci(uci)
        san = board.san(move)
        board.push(move)
        if i % 2 == 0:
            tokens.append(f"{i // 2 + 1}.")
        tokens.append(san)
        if clock:
            tokens.append(f"{{ [%clk {_clk(clocks[i])}] }}")
    headers = [
        '[Event "Rated game"]',
        '[Site "lichess.org"]',
        f'[TimeControl "{row["Time"]}"]',
        '[Result "*"]',
    ]
    return "\n".join(headers) + "\n\n" + " ".join(tokens) + " *\n"


def describe_sample(data, game_ids):
    """Rating and time-control summary of a set of games (to compare sample vs. all test games)."""
    g = data["games"].set_index("game_id").loc[game_ids]
    elo = pd.concat([g["WhiteElo"], g["BlackElo"]])
    return {
        "n_games": len(g),
        "elo_mean": float(elo.mean()),
        "elo_std": float(elo.std()),
        "elo_quartiles": [float(q) for q in elo.quantile([0.25, 0.5, 0.75])],
        "plies_median": float(g["n_plies"].median()),
        "time_category_share": g["Time"].map(time_category).value_counts(normalize=True).round(3).to_dict(),
    }

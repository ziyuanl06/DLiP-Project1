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

TENSOR_FORMAT = """\
The game is given as a sequence of board positions, one line per ply (half-move).
Line format:  ply N (White|Black moved) | clock S | <64 numbers>
- "ply N": the position right after the N-th half-move. Odd N: White just moved; even N: Black.
- "clock S": seconds left on the clock of the player who just moved.
- The 64 numbers are the squares in 8 groups of 8, separated by "/": the first group is
  rank 8 (a8 ... h8), the last group rank 1 (a1 ... h1); files a to h from left to right.
- Square codes: 0 = empty;
  1 white pawn, 2 white knight, 3 white bishop, 4 white rook, 5 white queen, 6 white king;
  7 black pawn, 8 black knight, 9 black bishop, 10 black rook, 11 black queen, 12 black king."""


def game_to_tensor_text(data, game_id, max_plies=None, clock=True):
    """One game in the numbers our models see, as text for the LLM (tensor variants C/D).

    Same information as load_data.load_game: per ply the board (as the 64 piece codes of
    boards.npy, equivalent to the 12x8x8 one-hot) and the clock (raw seconds instead of
    standardized: same information, but readable). No moves, no time control, no result.

    Args:
        data: output of compact_data.load_compact().
        game_id: the game.
        max_plies: keep only the first max_plies plies (None = whole game); as in game_to_pgn.
        clock: include the clock (False: as for the no-clock model).

    Returns:
        str, one line per ply; explain the format with TENSOR_FORMAT in the prompt.
    """
    rows = game_slice(data, game_id)
    boards = np.asarray(data["boards"][rows])
    clocks = np.asarray(data["clocks"][rows])
    if max_plies is not None:
        boards, clocks = boards[:max_plies], clocks[:max_plies]
    lines = []
    for i, (codes, sec) in enumerate(zip(boards, clocks)):
        ranks = " / ".join(" ".join(str(c) for c in codes[r * 8:(r + 1) * 8]) for r in range(8))
        side = "White" if i % 2 == 0 else "Black"
        clk = f" | clock {int(sec)}" if clock else ""
        lines.append(f"ply {i + 1} ({side} moved){clk} | {ranks}")
    return "\n".join(lines)
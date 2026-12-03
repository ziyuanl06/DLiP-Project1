"""Step 3/3: check that the compact data reproduces the original pkl files exactly.

    python scripts/verify_compact.py --src /Users/Shared/dlip/processed_v1 \
        --dst /Users/Shared/dlip/compact_v1 --n 1000

Compares, for random games: the 12x8x8 positions (exact), clocks via the ORIGINAL
time_to_seconds from ratingnet/src/chess_rating_net.py, evals, Elo, Time, Result, moves.
Only delete the original pkl files after this passes.
"""
import argparse
import os
import pickle
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))               # our own code (compact_data.py)
sys.path.insert(1, os.path.join(ROOT, "ratingnet", "src"))  # original code, left untouched
from compact_data import load_compact, game_slice, codes_to_onehot  # noqa: E402

try:
    from chess_rating_net import time_to_seconds as original_time_to_seconds  # noqa: E402
except ImportError as err:
    sys.exit(f"Could not import the original chess_rating_net.py ({err}). Run from the repo root.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = load_compact(args.dst)
    games = data["games"]
    rng = np.random.default_rng(args.seed)
    ids = rng.choice(len(games), size=min(args.n, len(games)), replace=False)
    ids = np.concatenate([[0, len(games) - 1], ids])  # always include first and last game

    for gid in ids:
        row = games.iloc[gid]
        assert row.game_id == gid
        with open(os.path.join(args.src, row.file), "rb") as f:
            g = pickle.load(f)
        sl = game_slice(data, gid)

        orig_pos = np.stack([np.asarray(p) for p in g["Positions"]]).astype(np.float32)
        assert np.array_equal(codes_to_onehot(data["boards"][sl]), orig_pos), f"positions differ: {row.file}"

        orig_clk = np.array([original_time_to_seconds(c) for c in g["Clocks"]])
        assert np.array_equal(data["clocks"][sl], orig_clk), f"clocks differ: {row.file}"

        orig_ev = np.array([float(e) for e in g["Evaluations"]], dtype=np.float32)
        assert np.array_equal(data["evals"][sl], orig_ev), f"evals differ: {row.file}"

        assert int(g["WhiteElo"]) == row.WhiteElo and int(g["BlackElo"]) == row.BlackElo, row.file
        assert g["Time"] == row.Time and g.get("Result") == row.Result, row.file
        assert " ".join(g.get("Moves", [])) == row.moves, row.file

    print(f"All checks passed on {len(ids)} games "
          f"({data['manifest']['n_games']} games, {data['manifest']['n_plies']} plies in total).")


if __name__ == "__main__":
    main()
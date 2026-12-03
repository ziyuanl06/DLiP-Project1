"""Step 2/3: merge shards into the final compact dataset.

    python scripts/merge_shards.py --dst /Users/Shared/dlip/compact_v1

Needs roughly 2x the final size in RAM (about 12 GB for 1.2M games).
"""
import argparse
import glob
import json
import os
from datetime import date

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    shard_dir = os.path.join(args.dst, "shards")

    with open(os.path.join(shard_dir, "convert_config.json")) as f:
        cfg = json.load(f)
    paths = sorted(glob.glob(os.path.join(shard_dir, "shard_*.npz")))
    expected = -(-cfg["n_files"] // cfg["shard_size"])  # ceil
    if len(paths) != expected:
        raise SystemExit(f"Found {len(paths)} shards, expected {expected}. Is conversion finished?")

    parts = [np.load(p) for p in paths]
    boards = np.concatenate([p["boards"] for p in parts])
    clocks = np.concatenate([p["clocks"] for p in parts])
    evals = np.concatenate([p["evals"] for p in parts])
    lengths = np.concatenate([p["lengths"] for p in parts])
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)

    games = pd.concat([pd.read_parquet(p.replace(".npz", "_meta.parquet")) for p in paths],
                      ignore_index=True)
    games.insert(0, "game_id", np.arange(len(games), dtype=np.int64))

    assert len(games) == len(lengths), "meta rows != games"
    assert (games["n_plies"].to_numpy() == lengths).all(), "n_plies mismatch"
    assert offsets[-1] == len(boards) == len(clocks) == len(evals), "ply count mismatch"
    assert boards.dtype == np.int8 and boards.min() >= 0 and boards.max() <= 12

    bad_path = os.path.join(shard_dir, "bad_files.tsv")
    n_bad = sum(1 for _ in open(bad_path)) if os.path.exists(bad_path) else 0

    for name, arr in [("boards", boards), ("clocks", clocks), ("evals", evals), ("offsets", offsets)]:
        np.save(os.path.join(args.dst, f"{name}.npy"), arr)
    games.to_parquet(os.path.join(args.dst, "games.parquet"), index=False)

    manifest = {
        "created": str(date.today()),
        "source": cfg["src"],
        "n_source_files": cfg["n_files"],
        "n_games": int(len(games)),
        "n_bad_files": n_bad,
        "n_plies": int(len(boards)),
        "boards": "int8 (n_plies, 64); 0=empty, k=channel k-1 of board_to_array one-hot; square index = row*8+col of the 8x8 plane",
        "clocks": "int32 seconds remaining (raw, not standardized)",
        "evals": "float32, as stored by format_data.py (mates mapped to +-200, final ply +-300/0)",
        "offsets": "int64 (n_games+1,); game i = rows offsets[i]:offsets[i+1]",
        "game_id": "row index in games.parquet = position in sorted(pkl filenames) after dropping bad files",
    }
    with open(os.path.join(args.dst, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    size_gb = sum(os.path.getsize(os.path.join(args.dst, f)) for f in os.listdir(args.dst)
                  if os.path.isfile(os.path.join(args.dst, f))) / 1e9
    print(json.dumps({k: manifest[k] for k in ("n_games", "n_bad_files", "n_plies")}, indent=2))
    print(f"Final size: {size_gb:.2f} GB in {args.dst}")
    if manifest["n_games"] + n_bad != cfg["n_files"]:
        print("WARNING: n_games + n_bad_files != n_source_files")


if __name__ == "__main__":
    main()
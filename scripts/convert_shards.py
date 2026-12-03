"""Step 1/3: convert per-game .pkl files (format_data.py output) into compact shards.

Run from the repo root, inside tmux:
    python scripts/convert_shards.py --src /Users/Shared/dlip/processed_v1 \
        --dst /Users/Shared/dlip/compact_v1 --workers 12

Pilot first (2 small shards, about a minute):
    python scripts/convert_shards.py --src ... --dst /Users/Shared/dlip/compact_pilot \
        --limit 2000 --shard-size 1000

Safe to interrupt: rerunning skips finished shards. Unreadable/invalid files are
logged to <dst>/shards/bad_files.tsv instead of crashing the run.
"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from compact_data import onehot_to_codes  # noqa: E402


def time_to_seconds(time_str):
    """Copied verbatim from src/chess_rating_net.py (verify_compact.py checks they agree)."""
    parts = time_str.split(':')
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def convert_game(g):
    """One unpickled game dict -> (codes, clocks, evals, meta). Raises on anything unexpected."""
    if not isinstance(g, dict):
        raise TypeError(f"not a game dict: {type(g).__name__}")  # format_data can save -1
    positions = g["Positions"]
    n = len(positions)
    if n == 0 or len(g["Clocks"]) != n or len(g["Evaluations"]) != n:
        raise ValueError(f"length mismatch: pos={n} clk={len(g['Clocks'])} eval={len(g['Evaluations'])}")
    stacked = np.stack([np.asarray(p) for p in positions])          # (n,12,8,8)
    codes = onehot_to_codes(stacked)
    clocks = np.array([time_to_seconds(c) for c in g["Clocks"]], dtype=np.int32)
    evals = np.array([float(e) for e in g["Evaluations"]], dtype=np.float32)
    meta = {
        "WhiteElo": int(g["WhiteElo"]), "BlackElo": int(g["BlackElo"]),
        "Result": g.get("Result"), "Time": g["Time"], "n_plies": n,
        "White": g.get("White"), "Black": g.get("Black"),          # only if your preprocessing saved them
        "moves": " ".join(g.get("Moves", [])),
    }
    return codes, clocks, evals, meta


def process_shard(job):
    shard_id, src, shard_dir, files = job
    out = os.path.join(shard_dir, f"shard_{shard_id:04d}.npz")
    if os.path.exists(out):
        return shard_id, -1, []
    codes, clocks, evals, lengths, metas, bad = [], [], [], [], [], []
    for fn in files:
        try:
            with open(os.path.join(src, fn), "rb") as f:
                g = pickle.load(f)
            c, k, e, m = convert_game(g)
        except Exception as err:  # noqa: BLE001 - log and continue
            bad.append((fn, repr(err)[:300]))
            continue
        codes.append(c); clocks.append(k); evals.append(e); lengths.append(len(c))
        m["file"] = fn
        metas.append(m)
    if lengths:
        boards_arr = np.concatenate(codes)
        clocks_arr, evals_arr = np.concatenate(clocks), np.concatenate(evals)
    else:
        boards_arr = np.zeros((0, 64), np.int8)
        clocks_arr, evals_arr = np.zeros(0, np.int32), np.zeros(0, np.float32)
    pd.DataFrame(metas).to_parquet(out.replace(".npz", "_meta.parquet"), index=False)
    tmp = out.replace(".npz", ".tmp.npz")
    np.savez(tmp, boards=boards_arr, clocks=clocks_arr, evals=evals_arr,
             lengths=np.array(lengths, dtype=np.int64))
    os.replace(tmp, out)  # npz only appears once complete -> a crash never leaves half a shard
    return shard_id, len(lengths), bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with per-game .pkl files")
    ap.add_argument("--dst", required=True, help="output folder for the compact dataset")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--shard-size", type=int, default=100_000)
    ap.add_argument("--limit", type=int, default=None, help="only the first N files (pilot)")
    args = ap.parse_args()

    shard_dir = os.path.join(args.dst, "shards")
    os.makedirs(shard_dir, exist_ok=True)

    t0 = time.time()
    files = sorted(f for f in os.listdir(args.src) if f.endswith(".pkl"))  # sorted -> reproducible ids
    if args.limit:
        files = files[:args.limit]
    print(f"{len(files)} pkl files listed in {time.time() - t0:.0f}s", flush=True)

    # Guard against resuming with different settings (shard contents would not match).
    cfg = {"src": os.path.abspath(args.src), "n_files": len(files), "shard_size": args.shard_size,
           "first_file": files[0] if files else None, "last_file": files[-1] if files else None}
    cfg_path = os.path.join(shard_dir, "convert_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            old = json.load(f)
        if old != cfg:
            sys.exit(f"Existing shards were made with different settings:\n{old}\nvs\n{cfg}\n"
                     f"Use a new --dst or delete {shard_dir}.")
    else:
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)

    jobs = [(i, args.src, shard_dir, files[s:s + args.shard_size])
            for i, s in enumerate(range(0, len(files), args.shard_size))]
    n_done = n_bad = 0
    t0 = time.time()
    with Pool(args.workers) as pool, open(os.path.join(shard_dir, "bad_files.tsv"), "a") as log:
        for k, (sid, n, bad) in enumerate(pool.imap_unordered(process_shard, jobs), 1):
            for fn, err in bad:
                log.write(f"{fn}\t{err}\n")
            log.flush()
            n_bad += len(bad)
            status = "skipped (already done)" if n < 0 else f"{n} games, {len(bad)} bad"
            n_done += max(n, 0)
            el = time.time() - t0
            eta = el / k * (len(jobs) - k)
            print(f"[{k}/{len(jobs)}] shard {sid}: {status} | elapsed {el/60:.1f} min, "
                  f"ETA {eta/60:.1f} min", flush=True)
    print(f"Done: {n_done} games converted, {n_bad} bad files this run. Next: merge_shards.py")


if __name__ == "__main__":
    main()
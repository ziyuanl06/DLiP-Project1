"""Helpers for the compact dataset format.

Format (one folder, e.g. /Users/Shared/dlip/compact_v1):
    boards.npy   (total_plies, 64) int8   0 = empty, k = channel k-1 of the original one-hot
                                          (channels 0-5 white P,N,B,R,Q,K; 6-11 black p,n,b,r,q,k)
    clocks.npy   (total_plies,)    int32  remaining clock in seconds (raw, NOT standardized)
    evals.npy    (total_plies,)    float32 engine eval as stored by format_data.py
    offsets.npy  (n_games + 1,)    int64  game i = rows offsets[i]:offsets[i+1]
    games.parquet  one row per game: game_id, file, WhiteElo, BlackElo, Result, Time,
                   n_plies, White, Black, moves (space-separated UCI)
    manifest.json  counts and encoding notes

The 12x8x8 tensor that reaches the model is identical to the original pipeline:
codes_to_onehot(...) reproduces format_data.board_to_array exactly (verified in verify_compact.py).
"""
import json
import os

import numpy as np
import pandas as pd

PIECE_CODES = np.arange(1, 13, dtype=np.int8)  # channel c <-> code c+1


def onehot_to_codes(onehot):
    """(n, 12, 8, 8) one-hot (numpy or torch) -> (n, 64) int8 codes."""
    a = np.asarray(onehot)
    if a.ndim != 4 or a.shape[1:] != (12, 8, 8):
        raise ValueError(f"unexpected position shape {a.shape}")
    if not np.isin(a, (0, 1)).all():
        raise ValueError("positions are not 0/1 one-hot")
    if a.sum(axis=1).max() > 1:
        raise ValueError("more than one piece on a square")
    codes = (a * PIECE_CODES.reshape(1, 12, 1, 1)).sum(axis=1)  # (n, 8, 8); empty -> 0
    return codes.astype(np.int8).reshape(len(a), 64)


def codes_to_onehot(codes):
    """(n, 64) int8 codes -> (n, 12, 8, 8) float32 one-hot (numpy)."""
    codes = np.asarray(codes)
    n = len(codes)
    return (codes.reshape(n, 1, 8, 8) == PIECE_CODES.reshape(1, 12, 1, 1)).astype(np.float32)


def codes_to_onehot_torch(codes):
    """Same as codes_to_onehot, for torch tensors (works on CPU or GPU/MPS).
    codes: (..., 64) integer tensor -> (..., 12, 8, 8) float32."""
    import torch
    pieces = torch.arange(1, 13, device=codes.device, dtype=codes.dtype).view(12, 1, 1)
    return (codes.view(*codes.shape[:-1], 1, 8, 8) == pieces).float()


def load_compact(folder, mmap=False):
    """Load the compact dataset. mmap=True avoids copying arrays into every DataLoader worker."""
    mode = "r" if mmap else None
    data = {name: np.load(os.path.join(folder, f"{name}.npy"), mmap_mode=mode)
            for name in ("boards", "clocks", "evals", "offsets")}
    data["games"] = pd.read_parquet(os.path.join(folder, "games.parquet"))
    with open(os.path.join(folder, "manifest.json")) as f:
        data["manifest"] = json.load(f)
    return data


def game_slice(data, game_id):
    """Row range of one game in boards/clocks/evals."""
    off = data["offsets"]
    return slice(int(off[game_id]), int(off[game_id + 1]))
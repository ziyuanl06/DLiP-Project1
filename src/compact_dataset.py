"""Drop-in replacement for ratingnet's ChessGamesDataset that reads the compact format.

Returns exactly the same dict per game as the original __getitem__
(ratingnet/src/chess_rating_net.py, lines 32-63), so the original collate_fn,
model, train_one_epoch, validate and test are used unchanged.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from compact_data import codes_to_onehot_torch


def categorize_time_control(estimated_duration):
    """Copied from ChessGamesDataset.categorize_time_control (original code)."""
    if estimated_duration < 29:
        return 'ultrabullet'
    elif estimated_duration < 179:
        return 'bullet'
    elif estimated_duration < 479:
        return 'blitz'
    elif estimated_duration < 1499:
        return 'rapid'
    else:
        return 'classical'


class CompactChessGamesDataset(Dataset):
    def __init__(self, data, game_ids, max_moves=100, ratings_mean=1514, ratings_std=366,
                 clocks_mean=273, clocks_std=380):
        """data: output of compact_data.load_compact(); game_ids: ids of this split."""
        self.boards = data["boards"]
        self.clocks = data["clocks"]
        self.offsets = data["offsets"]
        self.game_ids = np.asarray(game_ids, dtype=np.int64)
        self.max_moves = max_moves
        self.ratings_mean, self.ratings_std = ratings_mean, ratings_std
        self.clocks_mean, self.clocks_std = clocks_mean, clocks_std

        # Per-game metadata as plain arrays: pandas .iloc per item would be slow.
        g = data["games"].set_index("game_id").sort_index()
        self.white_elo = g["WhiteElo"].to_numpy()
        self.black_elo = g["BlackElo"].to_numpy()
        self.result = g["Result"].to_numpy()
        self.time_control = np.array([
            categorize_time_control(int(t.split('+')[0]) + 40 * int(t.split('+')[1]))
            for t in g["Time"]])

    def __len__(self):
        return len(self.game_ids)

    def __getitem__(self, idx):
        gid = self.game_ids[idx]
        s = int(self.offsets[gid])
        e = min(int(self.offsets[gid + 1]), s + self.max_moves)      # truncate to max_moves

        # original: clocks = [(time_to_seconds(c) - mean) / std ...] in Python floats -> torch.float
        clocks = (self.clocks[s:e].astype(np.float64) - self.clocks_mean) / self.clocks_std
        clocks = torch.tensor(clocks, dtype=torch.float)

        # original: torch.stack(game_info['Positions'])[:max_moves]  (float32 one-hot)
        positions = codes_to_onehot_torch(torch.from_numpy(np.asarray(self.boards[s:e], dtype=np.int64)))

        # original: tensor([WhiteElo, BlackElo], float) then standardized in float32
        targets = torch.tensor([float(self.white_elo[gid]), float(self.black_elo[gid])], dtype=torch.float)
        targets = (targets - self.ratings_mean) / self.ratings_std

        return {'positions': positions, 'clocks': clocks, 'targets': targets, 'length': len(positions),
                'time_control': str(self.time_control[gid]), 'white': False, 'last_rating': None,
                'result': self.result[gid]}
"""Input pipeline for the twist model (notebooks/2_twist.ipynb, Section 3).

Same inputs as the replication (load_data.py); only the target changes. The twist model
predicts after every ply, so the loss needs the ratings at every ply and a mask that says
which plies are real (not padding).

Steps:
    per_ply_targets      y (B, 2) + lengths -> y (B, T, 3): ratings at every ply + mask
    LiveGameDataset      load_data.GameDataset with per-ply targets
    make_datasets        train / val / test LiveGameDatasets with the settings from CONFIG

Batch format (x as in load_data.py, only y differs):
    x = {"boards":  (B, T, 8, 8, 12) float32
         "clocks":  (B, T, 1)        float32
         "lengths": (B,)             int32}
    y = (B, T, 3) float32
        y[..., 0:2]  standardized (White, Black) rating, the same at every ply of a game
        y[..., 2]    mask: 1 at the real plies (t < length), 0 at the padding

Why the mask is inside y: a Keras loss only gets (y_true, y_pred), not the inputs, so it
cannot see lengths. The loss splits y_true into ratings and mask (Section 4.3).
"""
import numpy as np

import load_data


def per_ply_targets(y, lengths, T):
    """One rating pair per game -> the same pair at every ply, plus the padding mask.

    Args:
        y: (B, 2) float32, standardized (White, Black) rating per game (load_data.make_batch).
        lengths: (B,) int, number of real plies per game.
        T: padded length of the batch (max_moves, 100).

    Returns:
        (B, T, 3) float32: [..., 0:2] the ratings repeated over T, [..., 2] the mask
        (1 where t < lengths[b], else 0). Padded plies keep the ratings too; the mask
        removes them from the loss.

    Example: y [[a, b]], lengths [2], T 3 -> [[[a, b, 1], [a, b, 1], [a, b, 0]]].
    """
    B = len(lengths)
    mask = np.arange(T)[None, :] < np.asarray(lengths)[:, None]           # (B, T) bool
    ratings = np.broadcast_to(y[:, None, :], (B, T, 2))                    # (B, T, 2)
    return np.concatenate([ratings, mask[..., None]], axis=-1).astype(np.float32)


class LiveGameDataset(load_data.GameDataset):
    """load_data.GameDataset with per-ply targets: y (B, T, 3) instead of (B, 2).

    Same arguments, shuffling and padding (T = max_moves) as GameDataset.
    """

    def __getitem__(self, idx):
        x, y = super().__getitem__(idx)
        T = x["boards"].shape[1]
        return x, per_ply_targets(y, x["lengths"], T)


def make_datasets(data, split_ids, cfg, use_clock=True, **kwargs):
    """Train / val / test LiveGameDatasets, with the same settings as load_data.make_datasets.

    Returns:
        A dict with the same keys as split_ids. train: cfg["training"]["batch_size"], shuffled
        every epoch; val / test: cfg["validation"]["batch_size"], fixed order.
    """
    datasets = {}
    for name, ids in split_ids.items():
        is_train = name == "train"
        batch_size = cfg["training"]["batch_size"] if is_train else cfg["validation"]["batch_size"]
        datasets[name] = LiveGameDataset(data, ids, cfg, batch_size,
                                         use_clock=use_clock, shuffle=is_train, **kwargs)
    return datasets

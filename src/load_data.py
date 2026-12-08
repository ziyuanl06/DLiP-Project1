"""Input pipeline for the Keras replication (notebooks/1_replication.ipynb, Section 4).

Turns the compact dataset (compact_data.load_compact) into padded batches for the model.
The data are loaded once by the caller and passed in as `data`; this module loads nothing itself.

Steps (one function each, Section 4a-4e):
    game_rows        4a  rows of one game, cut to the first max_moves plies
    boards_to_input  4b  board codes -> one-hot boards, channels-last
    normalize_*      4c  standardize clocks and ratings (denormalize_ratings: back to Elo)
    load_game            4a-4c for one game
    make_batch       4d  several games -> one padded batch
    GameDataset      4e  Keras dataset: batches from a list of game IDs, for model.fit / predict
    make_datasets        train / val / test GameDatasets with the settings from CONFIG

Usage:
    data = load_compact(CONFIG["data"]["compact_dir"], mmap=True)
    ds = make_datasets(data, {"train": train_ids, "val": val_ids, "test": test_ids}, CONFIG)
    model.fit(ds["train"], validation_data=ds["val"], ...)

References (same formulas, PyTorch):
    - CompactChessGamesDataset in src/compact_dataset.py   (one game)
    - collate_fn in ratingnet/src/chess_rating_net.py       (one batch)

Differences from the original:
    - Boards are channels-last (T, 8, 8, 12), not (T, 12, 8, 8): the TF CPU backend
      only supports channels-last convolutions (Section 2.5).
    - Normalization uses our own statistics (CONFIG["model"]["normalization"]),
      not the authors' 1514 / 366 and 273 / 380.

Batch format (what the model in model_rep.py expects):
    x = {"boards":  (B, T, 8, 8, 12) float32   one-hot, 0 after the end of a game
         "clocks":  (B, T, 1)        float32   standardized, 0 after the end of a game
         "lengths": (B,)             int32     number of real plies (<= max_moves)}
    y = (B, 2) float32                         standardized (White, Black) rating
    T = max_moves (100) in every batch from GameDataset: fixed, because model.fit fixes the
    batch shape from the first batches (see make_batch). make_batch alone pads to the longest game.
"""
import numpy as np
import keras

from compact_data import codes_to_onehot, game_slice


# --- 4a One game ------------------------------------------------------------------

def game_rows(data, game_id, max_moves):
    """Rows of one game in data["boards"] / data["clocks"], cut to the first max_moves plies.

    Args:
        data: output of compact_data.load_compact().
        game_id: the game's ID (= its row in games.parquet).
        max_moves: maximum number of plies to keep (CONFIG["model"]["max_moves"], 100).

    Returns:
        slice(start, end) with end - start = min(number of plies, max_moves).
        Same as min(offsets[i+1], offsets[i] + max_moves) in the original.

    Tested: game 0 -> slice(0, 42); game 15 (121 plies) -> 100 rows; the last game ends at
    the last row of boards; 2,000 random games all have min(n_plies, 100) rows.
    """
    game_slc = game_slice(data, game_id)
    end = min(game_slc.stop, game_slc.start + max_moves)
    return slice(game_slc.start, end)


# --- 4b Boards --------------------------------------------------------------------

def boards_to_input(board_codes):
    """Board codes of one game -> one-hot boards, channels-last.

    Args:
        board_codes: (T, 64) int8, data["boards"][rows]; 0 = empty, 1-12 = piece.

    Returns:
        (T, 8, 8, 12) float32, 1 where a piece stands, else 0.

    Position t (counted from 0) is the board AFTER ply t + 1, as stored by format_data.py, so
    position 0 is not the starting position: in game 0 (1. e4) the white e-pawn is already on e4.
    Layout: row = 8 - rank (row 0 = rank 8), column = file (a = 0);
    channels 0-5 = white P N B R Q K, 6-11 = black p n b r q k.
    Uses transpose, not reshape: reshape would mix up squares and channels.

    Tested: identical to codes_to_onehot(codes).transpose(0, 2, 3, 1), and the one-hot
    converts back to the stored codes exactly (300 random games).
    """
    oneh_board = codes_to_onehot(board_codes)
    oneh_board = oneh_board.transpose(0, 2, 3, 1)
    return(oneh_board)


# --- 4c Normalize -----------------------------------------------------------------

def normalize_clocks(clocks, norm, use_clock=True):
    """Raw clock times of one game -> standardized clock input for the model.

    Args:
        clocks: (T,) int32, remaining time in seconds after each ply (data["clocks"][rows]).
        norm: CONFIG["model"]["normalization"]; uses clock_mean (259.5) and clock_std (320.6).
        use_clock: False for the no-clock model.

    Returns:
        (T, 1) float32: (seconds - clock_mean) / clock_std, or all zeros if use_clock is False.

    Tested: game 0 (120 s) -> -0.435, converts back to the raw seconds; all zeros without clock.
    """
    if not use_clock:
        return np.zeros((len(clocks), 1), dtype=np.float32)

    clocks_norm = (clocks - norm["clock_mean"]) / norm["clock_std"]

    return clocks_norm[:, None].astype(np.float32)


def normalize_ratings(white_elo, black_elo, norm):
    """White and Black Elo of one game -> standardized target for the model.

    Args:
        white_elo, black_elo: ratings in Elo points.
        norm: CONFIG["model"]["normalization"]; uses ratings_mean (1605) and ratings_std (423).

    Returns:
        (2,) float32: (Elo - ratings_mean) / ratings_std for (White, Black).

    Tested: game 0 (852, 880) -> (-1.780, -1.714); denormalize_ratings gives 852, 880 back.
    """
    white_elo_norm = (white_elo - norm["ratings_mean"]) / norm["ratings_std"]
    black_elo_norm = (black_elo - norm["ratings_mean"]) / norm["ratings_std"]

    return np.array([white_elo_norm, black_elo_norm], dtype=np.float32)


def denormalize_ratings(y, norm):
    """Standardized ratings -> Elo points (the inverse of normalize_ratings).

    Args:
        y: (..., 2) standardized ratings, e.g. one target (2,) or model predictions (B, 2).
        norm: CONFIG["model"]["normalization"]; uses ratings_mean and ratings_std.

    Returns:
        Same shape as y: y * ratings_std + ratings_mean.

    Needed for the loss in Elo points and for the predictions (Sections 2.3, 7).
    Uses only * and +, so it works on NumPy arrays and on Keras / TensorFlow tensors.
    """
    elo_raw = y * norm["ratings_std"] + norm["ratings_mean"]

    return elo_raw


def load_game(data, game_id, cfg, use_clock=True):
    """One game -> the model inputs and target (4a-4c combined).

    Args:
        data: output of compact_data.load_compact().
        game_id: the game's ID.
        cfg: the full CONFIG; uses cfg["model"]["max_moves"] and cfg["model"]["normalization"].
        use_clock: False for the no-clock model (clocks all zeros).

    Returns:
        boards (T, 8, 8, 12), clocks (T, 1), target (2,), all float32; T <= max_moves.
        Same content as CompactChessGamesDataset.__getitem__ in the original.

    Tested: game 0 -> (42, 8, 8, 12), (42, 1), (2,); the target converts back to 852, 880.
    """
    rows = game_rows(data, game_id, cfg["model"]["max_moves"])
    boards = boards_to_input(data["boards"][rows])
    normalized_clocks = normalize_clocks(data["clocks"][rows], cfg["model"]["normalization"], use_clock)
    normalized_ratings = normalize_ratings(data["games"].loc[game_id, "WhiteElo"], data["games"].loc[game_id, "BlackElo"], cfg["model"]["normalization"])

    return boards, normalized_clocks, normalized_ratings


# --- 4d Batch ---------------------------------------------------------------------

def make_batch(games, pad_to=None):
    """Several games -> one batch, padded with zeros to pad_to plies, or to the longest game.

    Args:
        games: list of load_game() outputs, one (boards, clocks, target) tuple per game.
        pad_to: length T of every batch (GameDataset passes max_moves = 100). None: T = longest
            game in the batch, as pad_sequence in collate_fn.

    Why a fixed length: model.fit (TensorFlow backend) takes the batch shape from the first
    batches. If those have T = 100, a later batch with only shorter games (about 2 % of batches
    of 32: 88 % of games are shorter than 100 plies) stops training with a TypeError. The extra
    padding is masked, so the predictions are the same (Section 5.2).

    Returns:
        (x, y) in the batch format at the top of this file:
        x = {"boards": (B, T, 8, 8, 12), "clocks": (B, T, 1), "lengths": (B,)}, y = (B, 2).
        Each game fills its row from the start; the positions after its length stay 0.

    Tested: games 0, 1, 2 -> T = 79, lengths [42 31 79]; content unchanged, zeros after the end.
    With pad_to=100 -> T = 100, same content. fit on 200 games with a last batch of shorter
    games runs (failed before with the longest-game padding).
    """
    move_ls = [len(game[0]) for game in games]
    move_ls = np.array(move_ls, dtype=np.int32)

    T = int(move_ls.max()) if pad_to is None else pad_to
    B = len(move_ls)
    boards_arr  = np.zeros([B, T, 8, 8, 12], dtype = np.float32)
    clocks_arr  = np.zeros([B, T, 1], dtype = np.float32)
    ratings_arr = np.zeros([B, 2], dtype = np.float32)

    for i, (boards, clock, rat) in enumerate(games):
        n = len(boards)
        boards_arr[i, :n]  = boards
        clocks_arr[i, :n]  = clock
        ratings_arr[i] = rat

    return {"boards": boards_arr, "clocks": clocks_arr, "lengths": move_ls}, ratings_arr


# --- 4e Dataset -------------------------------------------------------------------

class GameDataset(keras.utils.PyDataset):
    """Keras dataset that builds batches from a list of game IDs (like DataLoader + collate_fn).

    Args:
        data: output of compact_data.load_compact().
        game_ids: IDs of the games in this split (copied, so the caller's array is not shuffled).
        cfg: the full CONFIG; uses "seed" for shuffling, plus what load_game needs.
        batch_size: games per batch (train 32; val / test 8192).
        use_clock: False for the no-clock model.
        shuffle: True for training: new order before every epoch, reproducible with the seed.
        **kwargs: Keras settings, e.g. workers=4 to build batches in parallel.

    Keras calls the methods itself during model.fit / model.predict:
        __len__       once, for the number of steps per epoch
        __getitem__   once per step, with idx = 0, 1, 2, ...
        on_epoch_end  after every epoch

    Tested: 100 games -> 4 batches (last one 4 games); all 864,000 train games -> 27,000;
    each game once per epoch; same seed -> same order; model.fit runs; ~9 ms per batch of 32.
    Every batch is padded to max_moves (T = 100), see make_batch.
    """

    def __init__(self, data, game_ids, cfg, batch_size, use_clock=True, shuffle=False, **kwargs):
        super().__init__(**kwargs)          # required by Keras (workers etc. go here)

        self.data = data
        self.game_ids = np.array(game_ids)  # a copy, so shuffling does not change the caller's IDs
        self.cfg = cfg
        self.batch_size = batch_size
        self.use_clock = use_clock
        self.shuffle = shuffle
        self.rng = np.random.default_rng(cfg["seed"])   # random generator for shuffling

        if self.shuffle:
            self.rng.shuffle(self.game_ids)  # first shuffle, before epoch 1 (in place, returns None)

    def __len__(self):
        """Number of batches: len(game_ids) / batch_size, rounded up (the last batch may be smaller)."""
        return -(-len(self.game_ids) // self.batch_size)

    def __getitem__(self, idx):
        """Batch number idx (0, 1, 2, ...) as (x, y), built from the next batch_size game IDs."""
        start = idx * self.batch_size
        batch_ids = self.game_ids[start : start + self.batch_size]
        games = [load_game(self.data, one_game, self.cfg, self.use_clock) for one_game in batch_ids]
        return make_batch(games, pad_to=self.cfg["model"]["max_moves"])

    def on_epoch_end(self):
        """Shuffle the game IDs again for the next epoch (training only)."""
        if self.shuffle:
            self.rng.shuffle(self.game_ids)


# --- Convenience ------------------------------------------------------------------

def make_datasets(data, split_ids, cfg, use_clock=True, **kwargs):
    """Train / val / test GameDatasets with the settings from CONFIG.

    Args:
        data: output of compact_data.load_compact().
        split_ids: {"train": ids, "val": ids, "test": ids}.
        cfg: the full CONFIG.
        use_clock: False gives the no-clock model's inputs (clocks all 0) for all three splits.
        **kwargs: passed to every GameDataset, e.g. workers=4.

    Returns:
        A dict with the same keys as split_ids:
        train: cfg["training"]["batch_size"] (32), shuffled every epoch.
        val / test: cfg["validation"]["batch_size"] (8192), fixed order (batch size only affects speed).

    Tested on the full split: 27,000 / 27 / 15 batches.
    """
    datasets = {}
    for name, ids in split_ids.items():
        is_train = name == "train"
        batch_size = cfg["training"]["batch_size"] if is_train else cfg["validation"]["batch_size"]
        datasets[name] = GameDataset(data, ids, cfg, batch_size,
                                     use_clock=use_clock, shuffle=is_train, **kwargs)
    return datasets

# DLiP Project — Pokey Elbows

## Weather report

🕶️ Good morning. It's December 10th, 2026, and once again... it's a Thursday.
Here in Amsterdam... some low clouds and fog. Rain coming in from the west. It's going to be wet today. And windy.
Nine, maybe eleven degrees Celsius. Forty-five to fifty-two Fahrenheit.
I'm wearing dark glasses today because I'm seeing the future - and it's looking very bright.
In the repository, `Leo_twist` came in out of the dark. Pull request number thirty-one. It merged. It's in `main` now.
The twist model finished training. It was tested on one hundred twenty thousand games.
Test MAE at the last ply: two hundred four Elo. The replication, which saw everything, both directions: two hundred nine.
Looking only backwards... and it came out ahead. Isn't that something.
We're headed towards blue skies and golden sunshine.
Everyone, have a great day!

**Team:** Leo Liu, David Cleve

We replicate and extend **Omori & Tadepalli (2025), _Chess Rating Estimation from Moves and Clock Times Using a CNN-LSTM_** ([arXiv:2409.11506](https://arxiv.org/abs/2409.11506), [DOI](https://doi.org/10.1007/978-3-031-86585-5_1)). The model predicts the Elo ratings of both players in a chess game from its moves and clock times.

## Poster

We are editing the A0 poster together in PowerPoint: [Pokey Elbows Poster.pptx](https://amsuni-my.sharepoint.com/:p:/r/personal/david_cleve_student_uva_nl/Documents/Pokey%20Elbows%20Poster.pptx?d=w6f343fc0d0f949e880270b0fcf1f916e&csf=1&web=1&e=ZjbZmb).

## Omori & Tadepalli's original task and model

- **Input:** the board position after each move, stored as a `T × 12 × 8 × 8` one-hot tensor (moves × piece types × rows × columns), plus the time left on each player's clock after the move.
- **Output:** a rating estimate for White and Black after every move.
- **Architecture:** a CNN learns positional features. These are combined with the clock times and fed into a bidirectional LSTM, which ends in a linear output layer.
- **Training:** batch size 32, learning rate 1e-4, weight decay 1e-5, 50 epochs, dropout 0.5, learning-rate patience 10, learning-rate factor 0.5.
- **Metrics:** mean absolute error (MAE) and mean squared error (MSE), reported per model (with or without clock times) and per time control. The paper reports an average MAE of 182 rating points.

## Data

The games come from the [Lichess database](https://database.lichess.org/). The paper used 1.2 million games from April 2021 to July 2024, 30,000 per month. One month of data is about 30 GB, so we use **600,000 games each from September and October 2026, 1.2 million games in total**. We keep only games that include engine evaluations and clock times.

| | White Elo | Black Elo | Moves per game |
|---|---:|---:|---:|
| Mean | 1604.6 | 1605.5 | 66.2 |
| Std | 423 | 423 | 28 |
| Range | 400–3362 | 400–3452 | 5–599 |

The original code stores each game as its own pickle file, about 253 GB in total. We convert them to a compact NumPy format of about 5–6 GB that reproduces the same input tensors exactly, so the whole dataset fits in memory. We split the data by game: 10% for testing, and 20% of the remaining games for validation.

## What we did

1. **Replication** ([`1_replication.ipynb`](notebooks/1_replication.ipynb)): we translated the authors' PyTorch model to Keras and trained it from scratch on our data, with and without clock times.
2. **Twist** ([`2_twist.ipynb`](notebooks/2_twist.ipynb)): a **live** rating estimate. The original model sees the whole game, including the moves still to come (bidirectional LSTM), before it guesses the ratings, so it only works once the game is over. Our twist model **only sees the moves played so far** (unidirectional LSTM) and gives a new estimate after every move, as a spectator would. It is trained on the average error over all moves, so that its early estimates are good too, not only the final one.

## Results

Test set: 120,000 games. MAE in Elo, lower is better. Mean baseline (predicting the average rating for everyone): 344.

| Model | Test MAE | Notes |
|---|---:|---|
| Paper (RatingNet, with clock) | 182 | their data, 2021–2024 |
| **Replication** in Keras, bidirectional LSTM, with clock | **209** | stopped early after 43 epochs |
| Replication, without clock | 234 | stopped early after 36 epochs |
| **Twist:** unidirectional LSTM, with clock, at the last move | **204** | estimate after every move, 57 epochs |
| Twist, averaged over all moves | 221 | |

- **Replication vs. the paper:** our error is higher than the paper's in every time control, by 17 (classical) to 36 Elo (bullet).
- **The twist works as well as the replication.** Seeing only the past moves and training on the average error over all moves costs nothing: at the end of the game, the twist model is even slightly better than the bidirectional replication (4.5 Elo, 95% interval 3.8–5.2), and at least as good in every time control.
- **Good estimates early in the game.** The twist's error falls quickly with the moves seen and is within 10% of its final error from **ply 18** (move 9) on. The bidirectional replication, given the same partial games, needs ply 27.
- **Training and validation loss** are tracked for all runs (learning curves in `results/*/figures/`).

### Implications

- **Live tracking of games is possible.** One model, run once per move, can show both players' estimated ratings during the game, e.g. for viewers of a live broadcast or for spotting a mismatched pairing. After about 18 plies the estimate is close to what the model knows at the end of the game.
- **No separate model per game stage is needed.** The live model is as accurate at the end of the game as the original, so it can replace it.
- **The estimates are still rough:** an error of about 200 Elo is useful for telling a beginner from a master, not for fine distinctions.

**Still open:** a causal Transformer as a second twist model (designed, not built), the LLM comparison ([`3_llm_comparison.ipynb`](notebooks/3_llm_comparison.ipynb), outline only), and the final report ([`final_notebook.ipynb`](notebooks/final_notebook.ipynb)).

## Repository layout

| Path | Contents |
|---|---|
| `ratingnet/` | The authors' original PyTorch code, unmodified |
| `notebooks/0_preprocessing.ipynb` | Data pipeline: pilot and full run, descriptive statistics, compact format, train/val/test split |
| `notebooks/1_replication.ipynb` | Replication: input pipeline, model, checks, training, test, comparison with the paper |
| `notebooks/2_twist.ipynb` | Twist: live model, training, error per move, recommended move |
| `notebooks/3_llm_comparison.ipynb`, `final_notebook.ipynb` | LLM comparison and final report (in progress) |
| `notebooks/config/` | Saved configurations of all runs |
| `src/` | Data loading, models and training: `*_rep.py` (replication), `*_twist.py` (twist), `compact_data.py`, `run_utils.py` |
| `scripts/` | Compact dataset (convert, merge, verify); GPU runs (`setup_gpu.sh`, `gpu_check.py`, `gpu_bench.py`, `sync_runs.sh`, `run_status.sh`) |
| `results/` | Metrics, training histories and figures of the replication and the twist |
| `chat history/` | Exported AI-assistant conversations |

## Setup

```bash
conda env create -f environment.yml
conda activate rating_env
```

Download the monthly `.pgn.zst` files from Lichess and set the paths and months in the configuration cell of [`notebooks/0_preprocessing.ipynb`](notebooks/0_preprocessing.ipynb).

The full training runs use a rented GPU and a config saved by the notebooks:

```bash
python src/train_rep.py   --config notebooks/config/replication_replication_v1.json [--no-clock]
python src/train_twist.py --config notebooks/config/twist_twist_lstm_v1.json
```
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

The A0 conference poster is edited together in PowerPoint on SharePoint: [Pokey Elbows Poster.pptx](https://amsuni-my.sharepoint.com/:p:/r/personal/david_cleve_student_uva_nl/Documents/Pokey%20Elbows%20Poster.pptx?d=w6f343fc0d0f949e880270b0fcf1f916e&csf=1&web=1&e=ZjbZmb).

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

## Our extensions (planned)

- **Keras:** translate the original PyTorch code to Keras.
- **Unidirectional LSTM:** test whether the model can estimate ratings without seeing the remainder of the game.
- **Training and validation loss:** the paper does not report these, so we track them to check for overfitting. If we find overfitting, we may adjust the CNN (number of layers, kernel size, padding).
- (**Per-move evaluation:** correlate the model's predicted rating change after each move with Stockfish's evaluation of the position, to test whether the per-move estimates are reliable.)
- (**LLM comparison:** prompt GPT-6 Luna through the OpenAI API to rate games, at an estimated cost of about $8 per 100,000 games.)

## Repository layout

| Path | Contents |
|---|---|
| `ratingnet/` | The authors' original PyTorch code, unmodified |
| `notebooks/0_preprocessing.ipynb` | Our pipeline: configuration, pilot run, full run, descriptive statistics, compact format, train/test split |
| `notebooks/config/` | The saved preprocessing configuration |
| `scripts/` | Converting, merging and verifying the compact dataset |
| `src/compact_data.py` | Helpers for the compact format |

## Setup

```bash
conda env create -f environment.yml
conda activate rating_env
```

Download the monthly `.pgn.zst` files from Lichess and set the paths and months in the configuration cell of [`notebooks/0_preprocessing.ipynb`](notebooks/0_preprocessing.ipynb).
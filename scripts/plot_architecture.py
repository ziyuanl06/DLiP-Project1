"""Draw the RatingNet (ChessEloPredictor) architecture as a block diagram.

Shapes and parameter counts match ratingnet/src/chess_rating_net.py with the
hyperparameters used in its main(): conv_filters=32, lstm_layers=3,
bidirectional=True, lstm_h=64, fc1_h=32, dropout_rate=0.5.

Usage:
    python scripts/plot_architecture.py [output_path]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("figures/ratingnet_architecture.png")

# Colors by layer type
C_INPUT = "#E8E8E8"
C_CNN = "#CFE2F3"
C_SEQ = "#D9EAD3"
C_HEAD = "#FCE5CD"
C_OUT = "#F4CCCC"
EDGE = "#444444"
MUTED = "#666666"

fig, ax = plt.subplots(figsize=(11, 13))
ax.set_xlim(0, 11)
ax.set_ylim(0.3, 13.4)
ax.axis("off")

BOX_X, BOX_W, BOX_H = 1.6, 5.8, 0.72
CX = BOX_X + BOX_W / 2


def box(y, title, detail, color, x=BOX_X, w=BOX_W, h=BOX_H):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=color, ec=EDGE, lw=1.2))
    ax.text(x + w / 2, y + 0.12, title, ha="center", va="center", fontsize=11, weight="bold")
    ax.text(x + w / 2, y - 0.17, detail, ha="center", va="center", fontsize=9, color="#333333")


def arrow(y0, y1, x=CX, label=None):
    ax.annotate("", xy=(x, y1), xytext=(x, y0),
                arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.2))
    if label:
        ax.text(x + 0.12, (y0 + y1) / 2, label, ha="left", va="center",
                fontsize=8.5, color=MUTED, family="monospace")


def side(y, text):
    """Parameter count, right of the box."""
    ax.text(BOX_X + BOX_W + 0.25, y, text, ha="left", va="center", fontsize=9, color=MUTED)


# Column header
ax.text(BOX_X + BOX_W + 0.25, 12.95, "parameters (PyTorch)", ha="left", fontsize=9, color=MUTED, style="italic")
ax.text(CX, 13.15, "RatingNet (ChessEloPredictor)", ha="center", fontsize=14, weight="bold")

# ---- Input -------------------------------------------------------------
y = 12.3
box(y, "Board positions (one per move)", "12 piece planes × 8 × 8,  up to T = 100 moves", C_INPUT)
arrow(y - BOX_H / 2, y - 1.3 + BOX_H / 2)
ax.text(CX + 0.12, y - BOX_H / 2 - 0.12, "[B·T, 12, 8, 8]", ha="left", va="center", fontsize=8.5, color=MUTED, family="monospace")

# ---- CNN encoder, applied to each move with shared weights ------------
cnn = [
    ("Conv 3×3 → BN → LeakyReLU → AvgPool 2×2", "12 → 32 channels", "[B·T, 32, 4, 4]", "3,552"),
    ("Conv 3×3 → BN → LeakyReLU → AvgPool 2×2", "32 → 64 channels", "[B·T, 64, 2, 2]", "18,624"),
    ("Conv 3×3 → BN → LeakyReLU → AvgPool 2×2", "64 → 128 channels", "[B·T, 128, 1, 1]", "74,112"),
    ("Conv 3×3 → BN → LeakyReLU → Dropout 0.5", "128 → 256 channels", "[B, T, 256]  (flatten)", "295,680"),
]
y_top_cnn = y - 1.3
for i, (t, d, shape, params) in enumerate(cnn):
    y = y_top_cnn - i * 1.05
    box(y, t, d, C_CNN)
    side(y, params)
    if i < len(cnn) - 1:
        arrow(y - BOX_H / 2, y - 1.05 + BOX_H / 2, label=shape)
y_bot_cnn = y
arrow(y - BOX_H / 2, y - 1.3 + BOX_H / 2)
ax.text(CX + 0.12, y - 1.3 + BOX_H / 2 + 0.14, "[B, T, 256]  (flatten)", ha="left", va="center", fontsize=8.5, color=MUTED, family="monospace")

# Dashed frame around the CNN
pad = 0.2
ax.add_patch(FancyBboxPatch((BOX_X - pad, y_bot_cnn - BOX_H / 2 - pad),
                            BOX_W + 2 * pad, (y_top_cnn - y_bot_cnn) + BOX_H + 2 * pad,
                            boxstyle="round,pad=0,rounding_size=0.15",
                            fc="none", ec="#3D85C6", lw=1.2, ls="--"))
ax.text(BOX_X - pad - 0.15, (y_top_cnn + y_bot_cnn) / 2,
        "Per-move CNN encoder\n(same weights for every move)",
        ha="right", va="center", fontsize=9.5, color="#3D85C6", rotation=90)

# ---- Concatenate with clock -------------------------------------------
y = y_bot_cnn - 1.3
box(y, "Concatenate", "board features (256) + clock (1) = 257 per move", C_SEQ)
# clock side-input
clock_x = BOX_X + BOX_W + 0.7
box(y, "Clock per move", "seconds left, standardized", C_INPUT, x=clock_x, w=2.5, h=0.62)
ax.annotate("", xy=(BOX_X + BOX_W, y), xytext=(clock_x, y),
            arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.2))
arrow(y - BOX_H / 2, y - 1.05 + BOX_H / 2, label="[B, T, 257]")

# ---- LSTM ---------------------------------------------------------------
y -= 1.05
box(y, "Bidirectional LSTM, 3 layers", "hidden 64 per direction; padding masked (packed sequence)", C_SEQ)
side(y, "364,032")
arrow(y - BOX_H / 2, y - 1.05 + BOX_H / 2, label="[B, T, 128]")

# ---- Head (applied at every move) --------------------------------------
y -= 1.05
box(y, "Linear → LeakyReLU → Dropout 0.5", "128 → 32", C_HEAD)
side(y, "4,128")
arrow(y - BOX_H / 2, y - 1.05 + BOX_H / 2, label="[B, T, 32]")

y -= 1.05
box(y, "Linear", "32 → 2", C_HEAD)
side(y, "66")
arrow(y - BOX_H / 2, y - 1.05 + BOX_H / 2, label="[B, T, 2]")

# ---- Output -------------------------------------------------------------
y -= 1.05
box(y, "Take the output at the last real move", "index lengths − 1 for each game", C_OUT)
arrow(y - BOX_H / 2, y - 1.05 + BOX_H / 2, label="[B, 2]")

y -= 1.05
box(y, "Predicted White Elo and Black Elo", "standardized; × 423 + 1605 gives Elo (our data).  Loss: L1 (MAE in Elo)", C_OUT)

# Footer
ax.text(CX, y - 0.85,
        "B = batch size, T = moves in the game (padded within a batch).  Total parameters: 760,194 (PyTorch; Keras counts 759,618, see Section 2.1).",
        ha="center", fontsize=9, color=MUTED)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved {OUT}")

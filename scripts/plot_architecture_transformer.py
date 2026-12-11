"""Draw the twist model 2b (causal Transformer, src/model_twist.py) as a block diagram.

Same style as scripts/plot_architecture.py (the replication). Shapes and parameter counts
match model_twist.build_transformer_model with the settings of notebooks/2_twist.ipynb,
Section 4.2.1: d_model 64, 3 blocks, 4 heads, ff_dim 256, dropout 0.1 inside the
Transformer, 0.5 in the CNN and head. Parameter counts are Keras counts (BatchNorm running
statistics included), as model_rep.layer_table prints them.

Usage:
    python scripts/plot_architecture_transformer.py [output_path]
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("figures/twist_transformer_architecture.png")

# Colors by layer type (as the replication figure; attention blocks in purple)
C_INPUT = "#E8E8E8"
C_CNN = "#CFE2F3"
C_SEQ = "#D9EAD3"
C_ATTN = "#E4D7F0"
C_HEAD = "#FCE5CD"
C_OUT = "#F4CCCC"
EDGE = "#444444"
MUTED = "#666666"
FRAME_CNN = "#3D85C6"
FRAME_TF = "#8E63B5"

fig, ax = plt.subplots(figsize=(11, 17.2))
ax.set_xlim(0, 11)
ax.set_ylim(0.3, 17.6)
ax.axis("off")

BOX_X, BOX_W, BOX_H = 1.6, 5.8, 0.72
CX = BOX_X + BOX_W / 2
STEP = 1.05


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


def down(y, label=None, step=STEP):
    """Arrow from the box at y to the next box below."""
    arrow(y - BOX_H / 2, y - step + BOX_H / 2, label=label)
    return y - step


def side(y, text):
    """Parameter count, right of the box."""
    ax.text(BOX_X + BOX_W + 0.25, y, text, ha="left", va="center", fontsize=9, color=MUTED)


def frame(y_top, y_bot, color, label, pad=0.2, left_pad=0.2):
    ax.add_patch(FancyBboxPatch((BOX_X - left_pad, y_bot - BOX_H / 2 - pad),
                                BOX_W + left_pad + pad, (y_top - y_bot) + BOX_H + 2 * pad,
                                boxstyle="round,pad=0,rounding_size=0.15",
                                fc="none", ec=color, lw=1.2, ls="--"))
    ax.text(BOX_X - left_pad - 0.15, (y_top + y_bot) / 2, label,
            ha="right", va="center", fontsize=9.5, color=color, rotation=90)


# Title and column header
ax.text(CX, 17.35, "Twist model 2b: causal Transformer", ha="center", fontsize=14, weight="bold")
ax.text(BOX_X + BOX_W + 0.25, 17.0, "parameters (Keras)", ha="left", fontsize=9, color=MUTED, style="italic")

# ---- Input --------------------------------------------------------------------------------
y = 16.4
box(y, "Board positions (one per ply)", "12 piece planes × 8 × 8,  up to T = 100 plies", C_INPUT)
arrow(y - BOX_H / 2, y - 1.3 + BOX_H / 2)
ax.text(CX + 0.12, y - BOX_H / 2 - 0.12, "[B·T, 12, 8, 8]", ha="left", va="center",
        fontsize=8.5, color=MUTED, family="monospace")

# ---- CNN encoder (as 2a and the replication) ----------------------------------------------
cnn = [
    ("Conv 3×3 → BN → LeakyReLU → AvgPool 2×2", "12 → 32 channels", "[B·T, 32, 4, 4]", "3,616"),
    ("Conv 3×3 → BN → LeakyReLU → AvgPool 2×2", "32 → 64 channels", "[B·T, 64, 2, 2]", "18,752"),
    ("Conv 3×3 → BN → LeakyReLU → AvgPool 2×2", "64 → 128 channels", "[B·T, 128, 1, 1]", "74,368"),
    ("Conv 3×3 → BN → LeakyReLU → Dropout 0.5", "128 → 256 channels", None, "296,192"),
]
y_top_cnn = y - 1.3
for i, (t, d, shape, params) in enumerate(cnn):
    y = y_top_cnn - i * STEP
    box(y, t, d, C_CNN)
    side(y, params)
    if shape:
        down(y, label=shape)
y_bot_cnn = y
frame(y_top_cnn, y_bot_cnn, FRAME_CNN, "Per-ply CNN encoder\n(same as 2a)")
arrow(y - BOX_H / 2, y - 1.3 + BOX_H / 2)
ax.text(CX + 0.12, y - 1.3 + BOX_H / 2 + 0.14, "[B, T, 256]  (flatten)", ha="left", va="center",
        fontsize=8.5, color=MUTED, family="monospace")

# ---- Concatenate with clock ---------------------------------------------------------------
y = y_bot_cnn - 1.3
box(y, "Concatenate", "board features (256) + clock (1) = 257 per ply", C_SEQ)
clock_x = BOX_X + BOX_W + 0.7
box(y, "Clock per ply", "seconds left, standardized", C_INPUT, x=clock_x, w=2.5, h=0.62)
ax.annotate("", xy=(BOX_X + BOX_W, y), xytext=(clock_x, y),
            arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.2))
y = down(y, label="[B, T, 257]")

# ---- Projection and positions -------------------------------------------------------------
box(y, "Linear (projection)", "257 → d_model = 64", C_SEQ)
side(y, "16,512")
y = down(y, label="[B, T, 64]")

box(y, "+ Position embedding → Dropout 0.1", "a learned vector for each ply number 0–99", C_SEQ)
side(y, "6,400")
y = down(y, label="[B, T, 64]", step=1.3)

# ---- Transformer blocks -------------------------------------------------------------------
y_top_tf = y
box(y, "LayerNorm → Causal multi-head self-attention", "4 heads × 16;  causal mask + padding mask  →  Dropout 0.1", C_ATTN)
ax.text(BOX_X + BOX_W + 0.5, y, "128 + 16,640", ha="left", va="center", fontsize=9, color=MUTED)
y_attn = y
y = down(y)
ax.text(CX + 0.25, y_attn - STEP / 2, "[B, T, 64]", ha="left", va="center",
        fontsize=8.5, color=MUTED, family="monospace")
box(y, "LayerNorm → Feed-forward", "Linear 64 → 256, GELU → Linear 256 → 64  →  Dropout 0.1", C_ATTN)
ax.text(BOX_X + BOX_W + 0.5, y, "128 + 33,088", ha="left", va="center", fontsize=9, color=MUTED)
y_ffn = y
y_bot_tf = y

# Residual connections: from the input of each sub-block around it, added at its output
res_x = BOX_X - 0.45
for y_box in (y_attn, y_ffn):
    y_in = y_box + BOX_H / 2 + 0.17
    y_out = y_box - BOX_H / 2 - 0.17
    ax.plot([CX, res_x, res_x], [y_in, y_in, y_out], color=FRAME_TF, lw=1.1)
    ax.annotate("", xy=(CX - 0.09, y_out), xytext=(res_x, y_out),
                arrowprops=dict(arrowstyle="-|>", color=FRAME_TF, lw=1.1))
    ax.add_patch(plt.Circle((CX, y_out), 0.09, fc="white", ec=FRAME_TF, lw=1.1, zorder=3))
    ax.text(CX, y_out, "+", ha="center", va="center", fontsize=8, color=FRAME_TF, zorder=4)
ax.text(res_x - 0.05, (y_attn + y_ffn) / 2, "residual", ha="right", va="center",
        fontsize=8, color=FRAME_TF, rotation=90)
frame(y_top_tf, y_bot_tf, FRAME_TF, "Transformer block\n× 3", pad=0.38, left_pad=0.75)
ax.text(BOX_X + BOX_W + 0.45, y_ffn - BOX_H / 2 - 0.62, "49,984 per block, × 3 = 149,952",
        ha="left", va="center", fontsize=9, color=FRAME_TF, weight="bold")

# Causal mask inset: which plies ply t can attend to
n, cell = 6, 0.19
gx, gy = BOX_X + BOX_W + 2.35, y_attn + 0.5
for r in range(n):
    for c in range(n):
        ax.add_patch(Rectangle((gx + c * cell, gy - (r + 1) * cell), cell, cell,
                               fc=FRAME_TF if c <= r else "white", ec="#BBBBBB", lw=0.6))
ax.text(gx + n * cell / 2, gy + 0.12, "causal mask", ha="center", va="bottom", fontsize=8.5, color=MUTED)
ax.text(gx - 0.08, gy - n * cell / 2, "ply t", ha="right", va="center", fontsize=8, color=MUTED, rotation=90)
ax.text(gx + n * cell / 2, gy - n * cell - 0.08, "attends to ply s ≤ t", ha="center", va="top",
        fontsize=8, color=MUTED)

y = down(y_bot_tf, step=1.45)
ax.text(CX + 0.12, y + BOX_H / 2 + 0.2, "[B, T, 64]", ha="left", va="center",
        fontsize=8.5, color=MUTED, family="monospace")

# ---- Final norm and head ------------------------------------------------------------------
box(y, "LayerNorm", "final normalization", C_ATTN)
side(y, "128")
y = down(y, label="[B, T, 64]")

box(y, "Linear → LeakyReLU → Dropout 0.5", "64 → 32  (same head as 2a, at every ply)", C_HEAD)
side(y, "2,080")
y = down(y, label="[B, T, 32]")

box(y, "Linear", "32 → 2", C_HEAD)
side(y, "66")
y = down(y, label="[B, T, 2]")

# ---- Output -------------------------------------------------------------------------------
box(y, "Predicted White Elo and Black Elo after every ply",
    "standardized; × 423 + 1605 gives Elo.  Loss: MAE over all real plies", C_OUT)

# Footer
ax.text(CX, y - 0.85,
        "B = batch size, T = plies in the game (padded to 100).  Total parameters: 568,066 (Keras; 2a LSTM: 543,554).",
        ha="center", fontsize=9, color=MUTED)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved {OUT}")

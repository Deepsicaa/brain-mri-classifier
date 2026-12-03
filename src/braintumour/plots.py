"""Static report figures (matplotlib). Palette: sequential blue ramp, categorical blue/orange."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SERIES = ["#2a78d6", "#eb6834"]
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f7f9fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def confusion_matrix_figure(cm: np.ndarray, labels: list[str], out, title: str):
    """Cells coloured by row-normalised recall; text shows count and row %."""
    row = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(6.4, 5.4), facecolor=SURFACE)
    ax.imshow(row, cmap=BLUE_RAMP, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            dark = row[i, j] > 0.55
            ax.text(j, i, f"{cm[i, j]}\n{row[i, j]:.0%}", ha="center", va="center", fontsize=10,
                    color="#ffffff" if dark else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right", color=INK_2)
    ax.set_yticks(range(len(labels)), labels, color=INK_2)
    ax.set_xlabel("Predicted label", color=INK_2)
    ax.set_ylabel("Dataset label", color=INK_2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xticks(np.arange(-.5, len(labels)), minor=True)
    ax.set_yticks(np.arange(-.5, len(labels)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def training_curves_figure(histories: dict, out):
    """Validation macro-F1 per epoch, one line per model, direct-labelled + legend."""
    fig, ax = plt.subplots(figsize=(7, 4), facecolor=SURFACE)
    for k, (name, h) in enumerate(histories.items()):
        c = SERIES[k % len(SERIES)]
        ax.plot(h.epoch, h.val_macro_f1, color=c, linewidth=2, label=name, marker="o", markersize=4)
        b = h.val_macro_f1.idxmax()
        ax.plot([h.epoch[b]], [h.val_macro_f1[b]], marker="o", markersize=9, markerfacecolor="none",
                markeredgecolor=c, markeredgewidth=2)
        ax.annotate(f"{name} best {h.val_macro_f1[b]:.3f} (epoch {int(h.epoch[b])})", (h.epoch[b], h.val_macro_f1[b]),
                    xytext=(-6, -16), textcoords="offset points", fontsize=8, color=INK, ha="right")
    ax.set_xlabel("Epoch", color=INK_2)
    ax.set_ylabel("Validation macro-F1", color=INK_2)
    ax.set_title("Validation macro-F1 by epoch", color=INK, fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, loc="lower right")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)

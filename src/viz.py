"""Drawing tools shared by every figure, with the same colours everywhere."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

GOOD_COLOUR = "#2a78d6"
DEFECT_COLOUR = "#E4003A"
MODEL_COLOURS = {"autoencoder": "#8c8c8c", "patchcore": "#4a3aa7"}  # grey for the baseline
MODEL_NAMES = {"autoencoder": "Autoencoder", "patchcore": "PatchCore"}
INK, SOFT_INK = "#191919", "#666666"

# One colour that goes from invisible to solid: more colour = more suspicious.
HEAT = LinearSegmentedColormap.from_list("heat", [(1.0, 0.42, 0.0, 0.0), (1.0, 0.42, 0.0, 0.95)])


@dataclass
class Part:
    """One row of a heatmap figure."""

    photo: np.ndarray  # (height, width, 3), values from 0 to 1
    mask: np.ndarray  # (height, width), 1 = defect
    heat: np.ndarray  # (height, width), the anomaly map
    caption: str
    rebuilt: np.ndarray | None = None  # only the autoencoder has one


def save(figure: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, facecolor="white")
    plt.close(figure)


def plot_heatmaps(
    parts: list[Part], output: Path, low: float, high: float, title: str, credit: str = ""
) -> None:
    """Photo, true defect and model heatmap side by side, one row per part.

    If the parts have a rebuilt photo, it is shown before the heatmap.

    All rows share the scale from `low` (no colour) to `high` (full colour). With a scale per
    image, even a perfect part would show a bright spot.
    """
    height = 2.7 * len(parts) + 1.5
    names = ["Photo", "True defect", "What looks suspicious"]
    if parts[0].rebuilt is not None:
        names.insert(2, "Rebuilt by the model")
    width = 2.7 * len(names) + 0.7
    figure, axes = plt.subplots(len(parts), len(names), figsize=(width, height), squeeze=False)
    for row, part in zip(axes, parts, strict=True):
        grey = np.repeat(part.photo.mean(axis=2, keepdims=True), 3, axis=2)
        row[0].imshow(part.photo)
        row[1].imshow(part.photo)
        if part.mask.any():
            row[1].contour(part.mask, levels=[0.5], colors=[DEFECT_COLOUR], linewidths=2)
        else:
            row[1].text(
                0.5, -0.03, "no defect", ha="center", va="top", fontsize=10,
                color=SOFT_INK, transform=row[1].transAxes,
            )  # fmt: skip
        if part.rebuilt is not None:
            row[2].imshow(part.rebuilt)
        row[-1].imshow(grey)  # grey photo, so the only colour is the heat
        heat = row[-1].imshow(part.heat, cmap=HEAT, vmin=low, vmax=high)
        row[0].set_ylabel(part.caption, fontsize=11, color=INK)
        for axis in row:
            axis.set_xticks([])
            axis.set_yticks([])
            axis.spines[:].set_visible(False)
    for axis, name in zip(axes[0], names, strict=True):
        axis.set_title(name, fontsize=13, color=INK)
    figure.suptitle(title, fontsize=16, fontweight="bold", color=INK, y=1 - 0.15 / height)
    figure.subplots_adjust(
        left=0.6 / width,
        right=1 - 0.1 / width,
        top=1 - 0.85 / height,
        bottom=0.65 / height,
        wspace=0.05,
        hspace=0.12,
    )
    bar_axis = figure.add_axes((1 - 2.3 / width, 0.42 / height, 1.7 / width, 0.1 / height))
    bar = figure.colorbar(heat, cax=bar_axis, orientation="horizontal")
    bar.set_ticks([low, high], labels=["normal", "very suspicious"])
    bar.ax.tick_params(length=0, labelsize=9, colors=SOFT_INK)
    bar.outline.set_visible(False)
    figure.text(0.02, 0.1 / height, credit, fontsize=6.5, color=SOFT_INK)
    save(figure, output)


def plot_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    output: Path,
    title: str,
    axis_name: str = "Anomaly score (further right = more suspicious)",
) -> None:
    """One dot per part: good parts below, defective parts above, and the alert threshold."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    alarm = scores > threshold
    rng = np.random.default_rng(0)  # spreads the dots vertically so they do not overlap
    figure, axis = plt.subplots(figsize=(9, 3.8))
    groups = ((0, "Good parts", GOOD_COLOUR), (1, "Defective parts", DEFECT_COLOUR))
    names = []
    for level, name, colour in groups:
        group = labels == level
        heights = level + rng.uniform(-0.22, 0.22, group.sum())
        axis.scatter(
            scores[group], heights, s=55, color=colour, alpha=0.8, edgecolor="white", linewidth=1
        )
        names.append(f"{name}\nalarms: {alarm[group].sum()} of {group.sum()}")
    axis.axvline(threshold, color=INK, linewidth=1.5)
    for side, text, align in ((-6, "passes", "right"), (6, "alarm", "left")):
        axis.annotate(
            text, (threshold, 1), xycoords=("data", "axes fraction"), xytext=(side, -4),
            textcoords="offset points", ha=align, va="top", fontsize=11, color=INK,
        )  # fmt: skip
    axis.set_ylim(-0.5, 1.75)
    axis.set_yticks([0, 1], labels=names, fontsize=11, color=INK)
    axis.set_xlabel(axis_name, fontsize=11, color=SOFT_INK)
    axis.set_title(title, fontsize=15, fontweight="bold", color=INK, loc="left", pad=12)
    axis.tick_params(length=0)
    axis.tick_params(axis="x", colors=SOFT_INK)
    axis.grid(axis="x", color="#e7e7e7")
    axis.set_axisbelow(True)
    axis.spines[:].set_visible(False)
    figure.tight_layout()
    save(figure, output)

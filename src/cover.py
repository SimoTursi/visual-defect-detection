"""Draw the pictures for quick readers: typical results, the idea, and every part as a dot.

The parts are not hand-picked: for each product, the caught defect with the middle score in the
final test. Uses only saved results. Run with: python -m src.cover
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, CATEGORIES, CREDIT, FIGURES_DIR, RAW_DIR
from src.data import load_image
from src.error_analysis import MODEL, add_ratio, heatmaps_are_saved, load_mistakes
from src.evaluation import VALIDATION_RESULTS
from src.final_test import FINAL_PREDICTIONS
from src.split import load_split
from src.viz import DEFECT_COLOUR, HEAT, INK, SOFT_INK, save

IDEA_CATEGORY = "capsule"
# Plain words for the dataset's own names. Any other name is shown as it is.
PLAIN_NAMES = {"broken small": "broken edge", "color": "wrong colour", "poke": "hole"}


def typical_caught(table: pd.DataFrame) -> pd.DataFrame:
    """For each product, the caught defect with the middle score."""
    caught = table[(table["label"] == 1) & table["alarm"]].sort_values("ratio", kind="stable")
    groups = [caught[caught["category"] == category] for category in CATEGORIES]
    return pd.concat([group.iloc[[len(group) // 2]] for group in groups])


def show_photo(axis: plt.Axes, photo: np.ndarray, case: dict | None = None) -> None:
    """The photo as it is or, with a case, in grey with the suspicious area in colour."""
    if case is None:
        axis.imshow(photo)
    else:
        axis.imshow(photo.mean(axis=2), cmap="gray", vmin=0, vmax=1)
        low, high = case["colours"]
        axis.imshow(case["heat"], cmap=HEAT, vmin=low, vmax=high)
    axis.set_axis_off()


def plot_hero(cases: list[dict], output: Path) -> None:
    """One column per product: the photo with the true defect, then what the model saw."""
    figure, axes = plt.subplots(2, len(cases), figsize=(12, 8.9))
    for (top, bottom), case in zip(axes.T, cases, strict=True):
        show_photo(top, case["photo"])
        top.contour(case["mask"], levels=[0.5], colors=[DEFECT_COLOUR], linewidths=2)
        product, defect = case["title"].split(", ")
        title = f"{product.capitalize()}: {PLAIN_NAMES.get(defect, defect)}"
        top.set_title(title, fontsize=15, color=INK, loc="left")
        show_photo(bottom, case["photo"], case)
    figure.text(0.02, 0.945, "It finds the defect and shows where", fontsize=22, weight="bold")
    figure.text(
        0.02, 0.055, "Top, red line: the true defect. Bottom, orange: what the model found "
        "suspicious.", fontsize=13, color=INK,
    )  # fmt: skip
    figure.text(0.02, 0.012, CREDIT, fontsize=7, color=SOFT_INK)
    figure.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.09, wspace=0.04, hspace=0.04)
    save(figure, output)


def plot_idea(good_photos: list[np.ndarray], case: dict, score: float, output: Path) -> None:
    """Three steps: learn from good parts, look at a new part, get a score and a marked area."""
    figure = plt.figure(figsize=(12, 5))
    steps = (
        ("1. Learn from good parts", "The model only sees photos of good parts."),
        ("2. Look at a new part", "Is there anything unusual?"),
        ("3. Get an answer", f"Score {score:.0f}: above 100, check the part."),
    )
    lefts = (0.02, 0.35, 0.68)
    for left, (title, text) in zip(lefts, steps, strict=True):
        figure.text(left, 0.92, title, fontsize=17, weight="bold", color=INK)
        figure.text(left, 0.855, text, fontsize=11.5, color=SOFT_INK)
    for number, photo in enumerate(good_photos):  # a 2 by 2 grid, as wide as one big photo
        row, column = divmod(number, 2)
        place = (lefts[0] + 0.151 * column, 0.4625 - 0.3625 * row, 0.149, 0.3575)
        show_photo(figure.add_axes(place), photo)
    show_photo(figure.add_axes((lefts[1], 0.1, 0.3, 0.72)), case["photo"])
    show_photo(figure.add_axes((lefts[2], 0.1, 0.3, 0.72)), case["photo"], case)
    figure.text(0.02, 0.02, CREDIT, fontsize=7, color=SOFT_INK)
    save(figure, output)


def plot_dots(table: pd.DataFrame, output: Path) -> None:
    """One dot per part of the final test. The dark ones are the mistakes."""
    defective, good = table[table["label"] == 1], table[table["label"] == 0]
    missed, stopped = int((~defective["alarm"]).sum()), int(good["alarm"].sum())
    groups = (
        (len(defective), missed, "defective parts", f"{len(defective) - missed} caught", "missed"),
        (len(good), stopped, "good parts", f"{len(good) - stopped} passed", "stopped by mistake"),
    )
    rows = 7
    widths = [int(np.ceil(total / rows)) for total, *_ in groups]
    figure, axes = plt.subplots(
        1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [widths[0], max(widths[1], 9)]}
    )
    for axis, width, (total, mistakes, name, right, wrong) in zip(
        axes, widths, groups, strict=True
    ):
        columns, lines = np.divmod(np.arange(total), rows)
        colours = [INK] * mistakes + ["#b9c3d6"] * (total - mistakes)
        axis.scatter(columns, -lines, s=190, color=colours)
        axis.set_xlim(-0.6, max(width, 9) - 0.4)
        axis.set_ylim(-rows + 0.4, 0.6)
        axis.set_aspect("equal", anchor="NW")
        axis.set_axis_off()
        axis.set_title(f"{total} {name}\n", fontsize=17, weight="bold", color=INK, loc="left")
        axis.text(-0.6, 0.85, f"{right}, {mistakes} {wrong}", fontsize=13, color=INK)
    figure.text(
        0.02, 0.04, "Each dot is one part of the final test. Dark dots are the mistakes.",
        fontsize=12, color=SOFT_INK,
    )  # fmt: skip
    figure.subplots_adjust(left=0.02, right=0.99, top=0.8, bottom=0.1, wspace=0.08)
    save(figure, output)


def main(figures: Path = FIGURES_DIR, maps_folder: Path = ARTIFACTS_DIR) -> None:
    if not heatmaps_are_saved(maps_folder):
        return
    limits = pd.read_csv(VALIDATION_RESULTS)
    limits = limits[limits["model"] == MODEL].set_index("category")
    table = pd.read_csv(FINAL_PREDICTIONS)
    table = add_ratio(table[table["model"] == MODEL], limits["threshold"])
    chosen = typical_caught(table)
    print(chosen[["path", "ratio", "points_at_defect"]].round(2).to_string(index=False))
    cases = load_mistakes(table, limits, chosen)
    plot_hero(cases, figures / "hero.png")

    split = load_split()
    good = split[(split["category"] == IDEA_CATEGORY) & (split["part"] == "fit")]["path"].iloc[:4]
    photos = [load_image(RAW_DIR / path).permute(1, 2, 0).numpy() for path in good]
    number = CATEGORIES.index(IDEA_CATEGORY)
    score = 100 * chosen["ratio"].iloc[number]
    plot_idea(photos, cases[number], score, figures / "idea.png")
    plot_dots(table, figures / "every_part.png")
    print(f"saved hero.png, idea.png and every_part.png in {figures}")


if __name__ == "__main__":
    main()

"""Draw the charts that summarise the validation results of every model judged so far.

Run with: python -m src.charts
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CATEGORIES, FIGURES_DIR
from src.evaluation import VALIDATION_PREDICTIONS
from src.metrics import wilson_interval
from src.viz import INK, MODEL_COLOURS, MODEL_NAMES, SOFT_INK, save


def count_alarms(predictions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Alarms, parts, rate per 100 and its plausible range, for each group."""
    table = predictions.groupby(by, sort=False)["alarm"].agg(alarms="sum", parts="size")
    ranges = [wilson_interval(int(row.alarms), int(row.parts)) for row in table.itertuples()]
    table["rate"] = 100 * table["alarms"] / table["parts"]
    table["low"] = [100 * low for low, _ in ranges]
    table["high"] = [100 * high for _, high in ranges]
    return table


def draw_bars(axis: plt.Axes, table: pd.DataFrame, groups: list[str], ranges: bool) -> None:
    """Horizontal bars: one group per row and one bar per model, always in the same order."""
    models = [name for name in MODEL_COLOURS if name in table.index.get_level_values("model")]
    height = 0.62 / len(models)
    for number, model in enumerate(models):
        rows = table.loc[model].reindex(groups)
        places = np.arange(len(groups)) + (number - (len(models) - 1) / 2) * height
        axis.barh(places, 100, height * 0.9, color="#f3f3f3")
        axis.barh(
            places, rows["rate"], height * 0.9, color=MODEL_COLOURS[model], label=MODEL_NAMES[model]
        )
        for place, row in zip(places, rows.itertuples(), strict=True):
            if ranges:
                axis.plot([row.low, row.high], [place, place], color=INK, linewidth=1.3)
            text = f"{row.alarms:.0f} of {row.parts:.0f}"
            axis.text(103, place, text, va="center", fontsize=10.5, color=INK)
    axis.set_yticks(range(len(groups)), labels=[name.replace("_", " ") for name in groups])
    axis.tick_params(axis="y", length=0, labelsize=11.5, labelcolor=INK)
    axis.set_xlim(0, 125)
    axis.set_xticks([0, 50, 100])
    axis.tick_params(axis="x", length=0, labelsize=9.5, labelcolor=SOFT_INK)
    axis.invert_yaxis()
    axis.spines[:].set_visible(False)


def add_legend(figure: plt.Figure, axis: plt.Axes) -> None:
    handles, names = axis.get_legend_handles_labels()
    if len(names) > 1:
        figure.legend(handles, names, loc="upper right", ncols=2, frameon=False, fontsize=11)


def title_for(predictions: pd.DataFrame, text: str) -> str:
    models = predictions["model"].unique()
    return f"{MODEL_NAMES[models[0]]}: {text}" if len(models) == 1 else text.capitalize()


def plot_results(
    predictions: pd.DataFrame, output: Path, source: str = "Validation images"
) -> None:
    """The two numbers that matter on a production line, for each category."""
    categories = [name for name in CATEGORIES if name in set(predictions["category"])]
    figure, axes = plt.subplots(1, 2, figsize=(11, 1.1 * len(categories) + 1.9))
    panels = (
        (1, "Defects caught, out of 100", "longer is better"),
        (0, "False alarms, out of 100 good parts", "shorter is better"),
    )
    for axis, (label, title, hint) in zip(axes, panels, strict=True):
        chosen = predictions[predictions["label"] == label]
        draw_bars(axis, count_alarms(chosen, ["model", "category"]), categories, ranges=True)
        axis.set_title(f"{title}\n", loc="left", fontsize=13, color=INK)
        axis.text(0, 1.03, hint, transform=axis.transAxes, fontsize=10.5, color=SOFT_INK)
    figure.suptitle(
        title_for(predictions, "how many parts are stopped?"),
        x=0.01, ha="left", fontsize=16, fontweight="bold", color=INK,
    )  # fmt: skip
    add_legend(figure, axes[0])
    note = f"{source}. Black line: plausible range (95%), wide because the parts are few."
    figure.text(0.01, 0.015, note, fontsize=9.5, color=SOFT_INK)
    figure.tight_layout(rect=(0, 0.05, 1, 0.98), w_pad=3)
    save(figure, output)


def plot_by_defect(
    predictions: pd.DataFrame, output: Path, source: str = "Validation images"
) -> None:
    """Which kinds of defect are caught and which are missed."""
    defective = predictions[predictions["label"] == 1]
    categories = [name for name in CATEGORIES if name in set(defective["category"])]
    orders = {}
    for category in categories:
        chosen = defective[defective["category"] == category]
        rates = chosen.groupby("defect_type")["alarm"].mean()
        orders[category] = rates.sort_values(ascending=False).index.tolist()
    sizes = [len(order) for order in orders.values()]
    figure, axes = plt.subplots(
        len(categories), 1, figsize=(8.5, 0.5 * sum(sizes) + 0.7 * len(sizes) + 1.3),
        height_ratios=sizes, squeeze=False,
    )  # fmt: skip
    for axis, category in zip(axes[:, 0], categories, strict=True):
        chosen = defective[defective["category"] == category]
        table = count_alarms(chosen, ["model", "defect_type"])
        draw_bars(axis, table, orders[category], ranges=False)
        axis.set_title(category.capitalize(), loc="left", fontsize=13, color=INK)
        if category != categories[-1]:
            axis.set_xticks([])
    figure.suptitle(
        title_for(defective, "which defects are caught?"),
        x=0.01, ha="left", fontsize=16, fontweight="bold", color=INK,
    )  # fmt: skip
    add_legend(figure, axes[0, 0])
    note = f"Defects caught, out of 100. {source}."
    figure.text(0.01, 0.008, note, fontsize=9.5, color=SOFT_INK)
    figure.tight_layout(rect=(0, 0.02, 1, 0.99))
    save(figure, output)


def main() -> None:
    predictions = pd.read_csv(VALIDATION_PREDICTIONS)
    defective = predictions[predictions["label"] == 1]
    print("defects caught\n", count_alarms(defective, ["model", "category"]).round(1), "\n")
    right_place = defective[defective["alarm"]].groupby(["model", "category"])["points_at_defect"]
    print("alarms that point at the defect\n", right_place.agg(["sum", "size"]), "\n")
    # Is size the problem? Compare the smaller half of the defects with the larger half.
    middle = defective.groupby("category")["defect_area_pct"].transform("median")
    size = (defective["defect_area_pct"] > middle).map({False: "smaller", True: "larger"})
    by_size = count_alarms(defective.assign(size=size), ["model", "category", "size"])
    print("defects caught by size\n", by_size[["alarms", "parts"]], "\n")
    # One pair of charts per model, plus the comparison as soon as there are two models.
    groups = dict(list(predictions.groupby("model")))
    if len(groups) > 1:
        groups["comparison"] = predictions
    for name, chosen in groups.items():
        for draw_chart, kind in ((plot_results, "results"), (plot_by_defect, "by_defect")):
            output = FIGURES_DIR / f"{name}_{kind}.png"
            draw_chart(chosen, output)
            print(f"saved {output}")


if __name__ == "__main__":
    main()

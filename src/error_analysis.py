"""Look at every mistake PatchCore made in the final test, using only the saved results.

Run with: python -m src.error_analysis
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.charts import count_alarms
from src.config import ARTIFACTS_DIR, CATEGORIES, CREDIT, FIGURES_DIR, RAW_DIR
from src.data import load_image, load_mask
from src.evaluation import VALIDATION_RESULTS, colour_range
from src.final_test import FINAL_PREDICTIONS
from src.split import load_split
from src.viz import DEFECT_COLOUR, HEAT, INK, SOFT_INK, plot_scores, save

MODEL = "patchcore"


def add_ratio(predictions: pd.DataFrame, thresholds: pd.Series) -> pd.DataFrame:
    """Score divided by the alarm level of its category, so all categories share one scale."""
    ratio = predictions["score"] / predictions["category"].map(thresholds)
    return predictions.assign(ratio=ratio)


def heatmaps_are_saved(folder: Path = ARTIFACTS_DIR) -> bool:
    """The final test heatmaps are too heavy for Git, so a new copy of the repo lacks them.

    Making them again would mean opening the final test twice. The figures are in the repo already.
    """
    if all((folder / f"final_maps_{MODEL}_{name}.npy").exists() for name in CATEGORIES):
        return True
    print("Skipped: these figures need the final test heatmaps, which are not on this computer.")
    print("The figures already in reports/figures/ were not changed.")
    return False


def load_mistakes(table: pd.DataFrame, limits: pd.DataFrame, chosen: pd.DataFrame) -> list[dict]:
    """Photo, mask and saved heatmap for each chosen row. `table` keeps the order of the maps."""
    mask_paths = load_split().set_index("path")["mask_path"]
    cases = []
    for row in chosen.itertuples():
        same = table[table["category"] == row.category]
        maps = np.load(ARTIFACTS_DIR / f"final_maps_{MODEL}_{row.category}.npy", mmap_mode="r")
        heat = np.array(maps[same["path"].tolist().index(row.path)])
        if not np.isclose(heat.max(), row.score, rtol=1e-3):
            raise RuntimeError(f"The saved heatmap does not match the saved score of {row.path}")
        limit = limits.loc[row.category]
        colours = colour_range(
            limit["median_score_held_out"],
            limit["threshold"],
            same["label"].to_numpy(),
            same["score"].to_numpy(),
        )
        mask_path = mask_paths[row.path]
        cases.append(
            {
                "photo": load_image(RAW_DIR / row.path).permute(1, 2, 0).numpy(),
                "mask": load_mask(RAW_DIR / mask_path if mask_path else None)[0].numpy(),
                "heat": heat,
                "colours": colours,
                "title": f"{row.category}, {row.defect_type.replace('_', ' ')}",
                "note": f"score: {100 * row.ratio:.0f}% of the alarm level",
            }
        )
    return cases


def plot_gallery(cases: list[dict], output: Path, title: str, subtitle: str) -> None:
    """Two cases per line. Each case: the photo with the true defect, and the heatmap."""
    lines = math.ceil(len(cases) / 2)
    height = 3.25 * lines + 1.4
    figure, axes = plt.subplots(lines, 4, figsize=(12, height), squeeze=False)
    for axis in axes.flat:
        axis.set_axis_off()
    for number, case in enumerate(cases):
        left, right = axes[number // 2][2 * (number % 2) : 2 * (number % 2) + 2]
        left.imshow(case["photo"])
        if case["mask"].any():
            left.contour(case["mask"], levels=[0.5], colors=[DEFECT_COLOUR], linewidths=1.5)
        right.imshow(case["photo"].mean(axis=2), cmap="gray", vmin=0, vmax=1)
        right.imshow(case["heat"], cmap=HEAT, vmin=case["colours"][0], vmax=case["colours"][1])
        left.set_title(case["title"], fontsize=11.5, color=INK, loc="left")
        right.set_title(case["note"], fontsize=10, color=SOFT_INK, loc="left")
    figure.text(0.02, 1 - 0.4 / height, title, fontsize=17, fontweight="bold", color=INK)
    figure.text(0.02, 1 - 0.68 / height, subtitle, fontsize=11.5, color=SOFT_INK)
    figure.text(0.02, 0.1 / height, CREDIT, fontsize=6.5, color=SOFT_INK)
    figure.subplots_adjust(
        left=0.02,
        right=0.98,
        top=1 - 1.05 / height,
        bottom=0.45 / height,
        wspace=0.05,
        hspace=0.16,
    )
    save(figure, output)


def main(figures: Path = FIGURES_DIR, maps_folder: Path = ARTIFACTS_DIR) -> None:
    if not heatmaps_are_saved(maps_folder):
        return
    limits = pd.read_csv(VALIDATION_RESULTS)
    limits = limits[limits["model"] == MODEL].set_index("category")
    table = pd.read_csv(FINAL_PREDICTIONS)
    table = add_ratio(table[table["model"] == MODEL], limits["threshold"])
    missed = table[(table["label"] == 1) & ~table["alarm"]].sort_values("ratio")
    false_alarms = table[(table["label"] == 0) & table["alarm"]].sort_values("ratio")
    columns = ["path", "defect_area_pct", "ratio", "points_at_defect"]
    print("missed defects\n", missed[columns].round(3).to_string(index=False), "\n")
    print("false alarms\n", false_alarms[["path", "ratio"]].round(3).to_string(index=False), "\n")
    defective = table[table["label"] == 1]
    caught = defective[defective["alarm"]]
    print(f"alarms that point at the defect: {caught['points_at_defect'].sum()} of {len(caught)}")
    print(count_alarms(defective, ["category", "defect_type"])[["alarms", "parts"]].to_string())

    plot_gallery(
        load_mistakes(table, limits, missed),
        figures / "final_missed.png",
        f"The {len(missed)} defects PatchCore missed",
        "Red line: true defect. Orange: what looked suspicious. All of them, none left out.",
    )
    plot_gallery(
        load_mistakes(table, limits, false_alarms),
        figures / "final_false_alarms.png",
        f"The {len(false_alarms)} good parts PatchCore stopped by mistake",
        "Orange: what looked suspicious. All of them, none left out.",
    )
    plot_scores(
        table["label"],
        table["ratio"],
        1.0,
        figures / "final_scores.png",
        "PatchCore, final test: how close were the mistakes?",
        "Score compared with the alarm level (1 = alarm)",
    )
    print(f"saved final_missed.png, final_false_alarms.png and final_scores.png in {figures}")


if __name__ == "__main__":
    main()

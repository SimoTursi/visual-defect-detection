"""How many good patches should PatchCore remember, and does it matter how we choose them?

Three options, judged on validation only:
- careful 1%:  the greedy coreset (the current setting)
- random 1%:   same size, chosen by chance
- careful 10%: ten times more patches

The 1% options are repeated with three seeds, to see how much the result moves by chance.
Rule fixed before running: keep 1% unless another option wins by more than those movements.

Finished runs are saved and skipped the next time. Run with: python -m src.coreset_test bottle
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import CATEGORIES, FIGURES_DIR, REPORTS_DIR, SEED
from src.device import get_device
from src.evaluation import judge, load_part
from src.patchcore import (
    PatchDescriber,
    choose_coreset,
    collect,
    distance_maps,
    short_descriptions,
)
from src.split import load_split
from src.viz import INK, MODEL_COLOURS, SOFT_INK, save

RESULTS = REPORTS_DIR / "coreset_test.csv"
OPTIONS = {  # name: (how to choose, share, seeds)
    "careful 1%": ("careful", 0.01, (SEED, SEED + 1, SEED + 2)),
    "random 1%": ("random", 0.01, (SEED, SEED + 1, SEED + 2)),
    "careful 10%": ("careful", 0.10, (SEED,)),
}


def choose(short: torch.Tensor, method: str, ratio: float, seed: int, rest: float) -> torch.Tensor:
    count = max(1, round(ratio * len(short)))
    if method == "random":
        return torch.randperm(len(short), generator=torch.Generator().manual_seed(seed))[:count]
    return choose_coreset(short, count, seed, rest)


def missing_runs(done: pd.DataFrame, category: str) -> list[tuple[str, int]]:
    finished = set(zip(done["category"], done["option"], done["seed"], strict=True))
    return [
        (option, seed)
        for option, (_, _, seeds) in OPTIONS.items()
        for seed in seeds
        if (category, option, seed) not in finished
    ]


def load_results(path: Path = RESULTS) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["category", "option", "seed"])


def run(category: str, describer: PatchDescriber, device: torch.device, rest: float) -> None:
    todo = missing_runs(load_results(), category)
    if not todo:
        print(f"{category}: already done")
        return
    print(f"\n=== {category}: {len(todo)} runs ===", flush=True)
    split = load_split()
    fit, held_out, validation = (
        load_part(split, category, part) for part in ("fit", "threshold", "validation")
    )
    short = short_descriptions(describer, fit.photos, device, SEED)
    for option, seed in todo:
        method, ratio, _ = OPTIONS[option]
        start = time.perf_counter()
        chosen = choose(short, method, ratio, seed, rest)
        choosing = time.perf_counter() - start
        bank = collect(describer, fit.photos, device, chosen)
        result = judge(
            lambda photos, bank=bank: distance_maps(describer, bank, photos, device),
            held_out,
            validation,
        ).results
        defective, good = int(validation.labels.sum()), int((validation.labels == 0).sum())
        row = {
            "category": category,
            "option": option,
            "seed": seed,
            "patches": len(bank),
            "bank_mb": bank.numel() * 4 / 1e6,
            "seconds_to_choose": choosing,
            "ms_per_image": result["ms_per_image"],
            "image_auroc": result["image_auroc"],
            "pixel_auroc": result["pixel_auroc"],
            "defects_caught": round(result["defects_caught_pct"] * defective / 100),
            "defects": defective,
            "false_alarms": round(result["false_alarms_per_100"] * good / 100),
            "good_parts": good,
        }
        table = pd.concat([load_results(), pd.DataFrame([row])], ignore_index=True)
        table.to_csv(RESULTS, index=False, float_format="%.6g")
        print(
            f"{option}, seed {seed}: caught {row['defects_caught']} of {defective}, false alarms "
            f"{row['false_alarms']} of {good}, image AUROC {row['image_auroc']:.4f}, "
            f"{row['ms_per_image']:.0f} ms per photo",
            flush=True,
        )
        if device.type == "mps":
            torch.mps.empty_cache()


def plot(table: pd.DataFrame, output: Path) -> None:
    """One dot per run: how many defects each option catches."""
    categories = [name for name in CATEGORIES if name in set(table["category"])]
    figure, axes = plt.subplots(1, len(categories), figsize=(3.7 * len(categories) + 1, 3.6))
    for axis, category in zip(np.atleast_1d(axes), categories, strict=True):
        for place, option in enumerate(OPTIONS):
            runs = table[(table["category"] == category) & (table["option"] == option)]
            caught = 100 * runs["defects_caught"] / runs["defects"]
            heights = place + np.linspace(-0.14, 0.14, len(runs)) if len(runs) > 1 else [place]
            axis.scatter(
                caught, heights, s=80, color=MODEL_COLOURS["patchcore"], edgecolor="white", zorder=3
            )
        axis.set_title(category.capitalize(), loc="left", fontsize=13, color=INK)
        axis.set_xlim(-4, 104)
        axis.set_xticks([0, 50, 100])
        axis.set_ylim(len(OPTIONS) - 0.5, -0.5)
        first = category == categories[0]
        axis.set_yticks(range(len(OPTIONS)), labels=list(OPTIONS) if first else [])
        axis.tick_params(length=0, labelsize=11, labelcolor=INK if first else SOFT_INK)
        axis.grid(axis="x", color="#e7e7e7")
        axis.spines[:].set_visible(False)
    figure.suptitle(
        "How many good patches must PatchCore remember?",
        x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK,
    )  # fmt: skip
    note = "Defects caught, out of 100. One dot per run. Validation images."
    figure.text(0.01, 0.02, note, fontsize=9.5, color=SOFT_INK)
    figure.tight_layout(rect=(0, 0.06, 1, 0.98))
    save(figure, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("categories", nargs="*", default=CATEGORIES)
    parser.add_argument("--rest", type=float, default=0.3, help="pauses while choosing patches")
    options = parser.parse_args()
    for category in options.categories:
        if category not in CATEGORIES:
            parser.error(f"unknown category {category!r}, choose from {', '.join(CATEGORIES)}")
    device = get_device()
    describer = PatchDescriber().to(device)
    for category in options.categories:
        run(category, describer, device, options.rest)
    table = load_results()
    wanted = ["patches", "bank_mb", "ms_per_image", "image_auroc", "defects_caught", "false_alarms"]
    summary = table.groupby(["category", "option"], sort=False)[wanted].mean()
    print("\naverage of the runs\n", summary.round(3).to_string())
    output = FIGURES_DIR / "coreset_test.png"
    plot(table, output)
    print(f"saved {output}")


if __name__ == "__main__":
    main()

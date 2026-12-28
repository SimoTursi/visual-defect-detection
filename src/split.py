"""Create the one and only split of the data, and save it to a file.

Each image goes to exactly one part:
- fit:        85% of train/good, the only images the models learn from
- threshold:  15% of train/good, used only to choose the alert threshold
- validation: half of test/, used for every choice (settings, threshold)
- test:       the other half of test/, used once, at the very end

Run with: python -m src.split
"""

import zlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CATEGORIES,
    RAW_DIR,
    SAME_PART_PAIRS,
    SEED,
    SPLIT_FILE,
    THRESHOLD_HOLDOUT,
)
from src.data import list_images


def pick(
    paths: Iterable[str],
    target: int,
    rng: np.random.Generator,
    pairs: Iterable[tuple[str, str]] = (),
) -> set[str]:
    """Pick exactly `target` paths at random, never separating two photos of the same part."""
    singles = sorted(paths)
    share = target / len(singles)
    chosen: set[str] = set()
    for pair in pairs:
        if set(pair) <= set(singles):
            singles = [path for path in singles if path not in pair]
            if rng.random() < share and len(chosen) + len(pair) <= target:
                chosen |= set(pair)
    missing = target - len(chosen)
    if missing > len(singles):
        raise ValueError("Cannot reach the target without separating a pair")
    return chosen | {str(path) for path in rng.permutation(singles)[:missing]}


def split_category(
    images: pd.DataFrame, seed: int = SEED, pairs: Iterable[tuple[str, str]] = SAME_PART_PAIRS
) -> pd.DataFrame:
    """Add the column `part`. Every defect type is divided in half between validation and test."""
    pairs = tuple(pairs)
    result = images.copy()
    result["part"] = ""
    for (category, source, defect_type), group in images.groupby(
        ["category", "source", "defect_type"]
    ):
        # Each group has its own seed, so adding a category later never changes the others.
        name = f"{category}/{source}/{defect_type}"
        rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
        if source == "train":
            target, picked_part, other_part = (
                round(THRESHOLD_HOLDOUT * len(group)),
                "threshold",
                "fit",
            )
        else:  # with an odd number, the extra image goes to the final test
            target, picked_part, other_part = len(group) // 2, "validation", "test"
        picked = pick(group["path"], target, rng, pairs)
        result.loc[group.index, "part"] = [
            picked_part if path in picked else other_part for path in group["path"]
        ]
    return result


def build_split(categories: Iterable[str] = CATEGORIES, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return pd.concat(
        [split_category(list_images(category, raw_dir)) for category in categories],
        ignore_index=True,
    )


def load_split(path: Path = SPLIT_FILE) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def save_once(split: pd.DataFrame, path: Path = SPLIT_FILE) -> str:
    """Write the split only if there is none. An existing split is never replaced."""
    if path.exists():
        if load_split(path).equals(split):
            return "already there and identical, nothing changed"
        raise RuntimeError(f"{path} is different from the new split: it was NOT replaced")
    path.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(path, index=False)
    return "created"


def main() -> None:
    split = build_split()
    print(f"{SPLIT_FILE.name}: {save_once(split)}\n")
    kind = split["label"].map({0: "good", 1: "defective"})
    counts = pd.crosstab([split["category"], kind.rename("kind")], split["part"])
    print(counts[["fit", "threshold", "validation", "test"]])


if __name__ == "__main__":
    main()

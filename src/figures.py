"""Draw the figures of the project and save them in reports/figures/.

Run with: python -m src.figures
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.config import CREDIT, FIGURES_DIR, RAW_DIR
from src.split import load_split
from src.viz import DEFECT_COLOUR, save

# One easy-to-see defect type per category, with a plain-language name.
EXAMPLES = {
    "bottle": ("broken_large", "broken edge"),
    "pill": ("contamination", "contamination"),
    "capsule": ("poke", "hole"),
}


def read(path: Path, mode: str) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def close_up_box(mask: np.ndarray, margin: float = 0.6) -> tuple[int, int, int]:
    """Square around the defect, kept inside the image. Returns top, left and side."""
    rows, columns = np.nonzero(mask)
    longest = max(np.ptp(rows), np.ptp(columns)) + 1
    limit = min(mask.shape)
    side = int(min(limit, max(longest * (1 + 2 * margin), limit * 0.15)))
    top = int(np.clip((rows.min() + rows.max() - side) // 2, 0, mask.shape[0] - side))
    left = int(np.clip((columns.min() + columns.max() - side) // 2, 0, mask.shape[1] - side))
    return top, left, side


def plot_examples(split: pd.DataFrame, output: Path, raw_dir: Path = RAW_DIR) -> None:
    """Good part, defective part, true defect and close-up: one row per category.

    Uses training and validation images only: the final test stays unseen until the end.
    """
    figure, axes = plt.subplots(len(EXAMPLES), 4, figsize=(12, 3.15 * len(EXAMPLES) + 0.9))
    titles = ("Good part", "Defective part", "Where the defect is", "Close-up")
    for row, (category, (defect_type, plain_name)) in zip(axes, EXAMPLES.items(), strict=True):
        images = split[split["category"] == category]
        good = images[images["part"] == "fit"].iloc[0]
        validation = images[images["part"] == "validation"]
        defective = validation[validation["defect_type"] == defect_type].iloc[0]
        photo = read(raw_dir / defective["path"], "RGB")
        mask = read(raw_dir / defective["mask_path"], "L") > 0
        top, left, side = close_up_box(mask)
        window = np.s_[top : top + side, left : left + side]

        row[0].imshow(read(raw_dir / good["path"], "RGB"))
        row[1].imshow(photo)
        row[2].imshow(photo)
        row[2].contourf(mask, levels=[0.5, 1], colors=[DEFECT_COLOUR], alpha=0.55)
        row[2].contour(mask, levels=[0.5], colors=[DEFECT_COLOUR], linewidths=1.5)
        row[3].imshow(photo[window])
        row[3].contour(mask[window], levels=[0.5], colors=[DEFECT_COLOUR], linewidths=2)
        row[0].set_ylabel(f"{category.capitalize()}\n({plain_name})", fontsize=13)
        for axis in row:
            axis.set_xticks([])
            axis.set_yticks([])
            axis.spines[:].set_visible(False)
    for axis, title in zip(axes[0], titles, strict=True):
        axis.set_title(title, fontsize=14)
    figure.suptitle("What the system must learn to spot", fontsize=18, fontweight="bold")
    figure.text(0.5, 0.008, CREDIT, ha="center", fontsize=8, color="#555555")
    figure.tight_layout(rect=(0, 0.045, 1, 0.985))
    save(figure, output)


def main() -> None:
    output = FIGURES_DIR / "good_and_defective_parts.png"
    plot_examples(load_split(), output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

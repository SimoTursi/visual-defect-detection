"""Look for photos that are identical, or that show the same part twice.

Why: if one copy is used to make choices and the other is in the final test, the test is too easy.
The script only ranks the most similar pairs. A person decides by looking at them, because parts
photographed in the same position look alike even when they are different parts.
Limit: the same part photographed in another position or rotated would not be found.

Run with: python -m src.duplicates
"""

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.config import ARTIFACTS_DIR, CATEGORIES, RAW_DIR, REPORTS_DIR
from src.data import list_images

THUMBNAIL = 64


def closest_pairs(category: str, raw_dir: Path = RAW_DIR, top: int = 10) -> pd.DataFrame:
    """Compare every pair of photos and return the most similar ones.

    `difference` is the typical gap between two pixels, from 0 (same) to 255, on small copies.
    """
    paths = list_images(category, raw_dir)["path"].tolist()
    hashes, thumbnails = [], []
    for path in paths:
        with Image.open(raw_dir / path) as image:
            photo = image.convert("RGB")
        hashes.append(hashlib.sha256(photo.tobytes()).hexdigest())
        small = photo.resize((THUMBNAIL, THUMBNAIL), Image.Resampling.BOX)
        thumbnails.append(np.asarray(small, dtype=np.float32).ravel())
    pixels = np.stack(thumbnails)
    rows = []
    for i in range(len(paths) - 1):
        differences = np.sqrt(((pixels[i + 1 :] - pixels[i]) ** 2).mean(axis=1))
        for j in np.argsort(differences)[:top]:
            other = i + 1 + int(j)
            rows.append(
                {
                    "category": category,
                    "difference": round(float(differences[j]), 2),
                    "identical": hashes[i] == hashes[other],
                    "first": paths[i],
                    "second": paths[other],
                }
            )
    table = pd.DataFrame(rows)
    order = table.sort_values(["identical", "difference"], ascending=[False, True])
    return order.head(top).reset_index(drop=True)


def plot_pairs(pairs: pd.DataFrame, output: Path, raw_dir: Path = RAW_DIR) -> None:
    """Show each pair and the difference between the two photos, made 5 times stronger."""
    figure, axes = plt.subplots(len(pairs), 3, figsize=(7.5, 2.6 * len(pairs)), squeeze=False)
    for row, pair in zip(axes, pairs.itertuples(), strict=True):
        photos = []
        for path in (pair.first, pair.second):
            with Image.open(raw_dir / path) as image:
                photos.append(np.asarray(image.convert("RGB").resize((400, 400)), dtype=int))
        gap = np.clip(5 * np.abs(photos[0] - photos[1]), 0, 255)
        titles = (pair.first, pair.second, f"difference x5 (score {pair.difference})")
        for axis, picture, title in zip(row, (*photos, gap), titles, strict=True):
            axis.imshow(picture.astype(np.uint8))
            axis.set_title(title, fontsize=7)
            axis.axis("off")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=110)
    plt.close(figure)


def main() -> None:
    table = pd.concat([closest_pairs(category) for category in CATEGORIES], ignore_index=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    table.to_csv(REPORTS_DIR / "closest_pairs.csv", index=False)
    print(f"Identical photos: {int(table['identical'].sum())}")
    print(table.groupby("category", sort=False).head(4).to_string(index=False))
    output = ARTIFACTS_DIR / "closest_pairs.png"  # a working check, so it stays out of Git
    plot_pairs(table.groupby("category", sort=False).head(4), output)
    print(f"\nLook at the pairs in {output}")


if __name__ == "__main__":
    main()

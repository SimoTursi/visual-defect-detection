"""Build the PatchCore memory bank for one or more categories and judge it on validation.

A bank already built with the same settings is reused, unless --rebuild is given.
Run with: python -m src.run_patchcore bottle
"""

import argparse
import time
from pathlib import Path

import torch

from src.config import ARTIFACTS_DIR, CATEGORIES, IMAGE_SIZE, SEED
from src.device import get_device
from src.evaluation import by_defect_type, draw, judge, load_part, save_judgement
from src.patchcore import PatchDescriber, build_bank, distance_maps
from src.split import load_split


def bank_settings(ratio: float) -> dict[str, float]:
    return {"ratio": ratio, "seed": SEED, "image_size": IMAGE_SIZE}


def save_bank(bank: torch.Tensor, category: str, ratio: float, folder: Path) -> None:
    folder.mkdir(exist_ok=True)
    content = {"settings": bank_settings(ratio), "bank": bank}
    torch.save(content, folder / f"patchcore_{category}.pt")


def load_bank(category: str, ratio: float, folder: Path) -> torch.Tensor | None:
    """Return the saved bank if it was built with these settings, otherwise None."""
    path = folder / f"patchcore_{category}.pt"
    if not path.exists():
        return None
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return saved["bank"] if saved["settings"] == bank_settings(ratio) else None


def run(category: str, describer: PatchDescriber, ratio: float, rebuild: bool) -> None:
    device = get_device()
    split = load_split()
    print(f"\n=== {category} (device: {device}) ===")
    bank = None if rebuild else load_bank(category, ratio, ARTIFACTS_DIR)
    if bank is not None:
        print("using the saved memory bank")
    else:
        photos = load_part(split, category, "fit").photos
        print(f"building the memory bank from {len(photos)} good photos")
        start = time.perf_counter()
        bank = build_bank(describer, photos, device, ratio, SEED)
        print(f"done in {time.perf_counter() - start:.0f} s")
        save_bank(bank, category, ratio, ARTIFACTS_DIR)
        del photos
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"memory bank: {len(bank)} patches, {bank.numel() * 4 / 1e6:.0f} MB")

    held_out = load_part(split, category, "threshold")
    validation = load_part(split, category, "validation")
    judgement = judge(
        lambda photos: distance_maps(describer, bank, photos, device), held_out, validation
    )
    save_judgement("patchcore", category, validation, judgement)
    print("\nvalidation results")
    for name, value in judgement.results.items():
        print(f"  {name}: {value:.4g}")
    print(by_defect_type(validation, judgement).to_string())
    for path in draw("patchcore", "PatchCore", category, validation, judgement):
        print(f"saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("categories", nargs="*", default=CATEGORIES)
    parser.add_argument("--ratio", type=float, default=0.01, help="share of good patches to keep")
    parser.add_argument("--rebuild", action="store_true", help="ignore a saved memory bank")
    options = parser.parse_args()
    for category in options.categories:
        if category not in CATEGORIES:
            parser.error(f"unknown category {category!r}, choose from {', '.join(CATEGORIES)}")
    describer = PatchDescriber().to(get_device())
    for category in options.categories:
        run(category, describer, options.ratio, options.rebuild)


if __name__ == "__main__":
    main()

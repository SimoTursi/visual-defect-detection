"""Train the autoencoder on one or more categories and judge it on validation.

A model that is already trained with the same settings is reused, unless --retrain is given.
Run with: python -m src.train_autoencoder bottle
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from src.autoencoder import Autoencoder, error_maps, rebuild, train
from src.config import ARTIFACTS_DIR, CATEGORIES, SEED
from src.device import get_device
from src.evaluation import by_defect_type, draw, judge, load_part, save_judgement
from src.split import load_split


def load_trained(
    category: str, epochs: int, latent: int, folder: Path = ARTIFACTS_DIR
) -> Autoencoder | None:
    """Return the saved model if it was trained with these settings, otherwise None."""
    weights_file = folder / f"autoencoder_{category}.pt"
    history_file = folder / f"autoencoder_{category}.csv"
    if not (weights_file.exists() and history_file.exists()):
        return None
    saved = torch.load(weights_file, map_location="cpu", weights_only=True)
    if saved["latent"] != latent or len(pd.read_csv(history_file)) != epochs:
        return None
    model = Autoencoder(latent)
    model.load_state_dict(saved["weights"])
    return model.eval()


def save_trained(
    model: Autoencoder, history: list[dict], category: str, folder: Path = ARTIFACTS_DIR
) -> None:
    folder.mkdir(exist_ok=True)
    weights = {name: value.cpu() for name, value in model.state_dict().items()}
    torch.save({"latent": model.latent, "weights": weights}, folder / f"autoencoder_{category}.pt")
    pd.DataFrame(history).to_csv(folder / f"autoencoder_{category}.csv", index=False)


def run(category: str, epochs: int, latent: int, rest: float, retrain: bool) -> None:
    device = get_device()
    split = load_split()
    print(f"\n=== {category} (device: {device}) ===\nloading images")
    held_out = load_part(split, category, "threshold")
    model = None if retrain else load_trained(category, epochs, latent)
    if model is not None:
        print("already trained with these settings: using the saved model")
    else:
        fit = load_part(split, category, "fit")
        start = time.perf_counter()
        model, history = train(
            fit.photos, held_out.photos, device, epochs, latent, seed=SEED, rest=rest
        )
        print(f"training took {time.perf_counter() - start:.0f} s on {len(fit.photos)} photos")
        save_trained(model, history, category)
        del fit
    if device.type == "mps":
        torch.mps.empty_cache()  # give back the memory used for training
    model.to(device)
    validation = load_part(split, category, "validation")

    judgement = judge(
        lambda photos: error_maps(photos, rebuild(model, photos, device)), held_out, validation
    )
    save_judgement("autoencoder", category, validation, judgement)
    print("\nvalidation results")
    for name, value in judgement.results.items():
        print(f"  {name}: {value:.4g}")
    print(by_defect_type(validation, judgement).to_string())
    rebuilt = rebuild(model, validation.photos, device)
    for path in draw("autoencoder", "Autoencoder", category, validation, judgement, rebuilt):
        print(f"saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("categories", nargs="*", default=CATEGORIES)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--latent", type=int, default=64)
    parser.add_argument("--rest", type=float, default=0.5, help="pause after each step")
    parser.add_argument("--retrain", action="store_true", help="ignore a saved model")
    options = parser.parse_args()
    for category in options.categories:
        if category not in CATEGORIES:
            parser.error(f"unknown category {category!r}, choose from {', '.join(CATEGORIES)}")
    for category in options.categories:
        run(category, options.epochs, options.latent, options.rest, options.retrain)


if __name__ == "__main__":
    main()

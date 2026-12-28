"""Show the autoencoder and PatchCore side by side on the same defective parts.

Needs the results of both models. Run with: python -m src.compare
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.autoencoder import error_maps, rebuild
from src.config import ARTIFACTS_DIR, CATEGORIES, CREDIT, FIGURES_DIR, IMAGE_SIZE, RAW_DIR
from src.data import load_image, load_mask
from src.device import get_device
from src.evaluation import VALIDATION_PREDICTIONS, VALIDATION_RESULTS, colour_range
from src.metrics import finish_maps
from src.patchcore import PatchDescriber, distance_maps
from src.run_patchcore import load_bank
from src.split import load_split
from src.train_autoencoder import load_trained
from src.viz import DEFECT_COLOUR, HEAT, INK, MODEL_NAMES, SOFT_INK, save

MODELS = ("autoencoder", "patchcore")


def pair_up(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per defective part, with the verdict of both models."""
    defective = predictions[predictions["label"] == 1]
    return defective.pivot(
        index=["category", "defect_type", "path"], columns="model", values=["alarm", "score"]
    ).reset_index()


def choose_parts(predictions: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    """Typical cases, always the middle one of its group: (category, path, defect type, story)."""
    parts = pair_up(predictions)
    first, second = (parts["alarm"][model].astype(bool) for model in MODELS)
    stories = [
        ((parts["category"] == category) & ~first & second, "only PatchCore\ncatches it")
        for category in CATEGORIES
    ]
    stories.append((first & ~second, "only the autoencoder\ncatches it"))
    stories.append((~first & ~second, "both miss it"))
    chosen = []
    for group, story in stories:
        rows = parts[group]
        if len(rows):
            order = rows["score"]["patchcore"].astype(float).to_numpy().argsort(kind="stable")
            row = rows.iloc[order[len(order) // 2]]
            chosen.append(
                (row[("category", "")], row[("path", "")], row[("defect_type", "")], story)
            )
    return chosen


def count_verdicts(predictions: pd.DataFrame) -> pd.Series:
    parts = pair_up(predictions)
    names = {
        (True, True): "both catch it",
        (False, True): "only PatchCore",
        (True, False): "only the autoencoder",
        (False, False): "both miss it",
    }
    verdicts = zip(parts["alarm"][MODELS[0]], parts["alarm"][MODELS[1]], strict=True)
    return pd.Series([names[bool(a), bool(b)] for a, b in verdicts]).value_counts()


def plot_side_by_side(rows: list[dict], output: Path) -> None:
    height = 2.7 * len(rows) + 1.4
    figure, axes = plt.subplots(len(rows), 4, figsize=(12, height), squeeze=False)
    for line, row in zip(axes, rows, strict=True):
        line[0].imshow(row["photo"])
        line[1].imshow(row["photo"])
        line[1].contour(row["mask"], levels=[0.5], colors=[DEFECT_COLOUR], linewidths=2)
        for axis, model in zip(line[2:], MODELS, strict=True):
            heat, (low, high), alarm = row[model]
            axis.imshow(row["photo"].mean(axis=2), cmap="gray", vmin=0, vmax=1)
            axis.imshow(heat, cmap=HEAT, vmin=low, vmax=high)
            axis.set_xlabel("alarm" if alarm else "no alarm", fontsize=11, color=INK)
        line[0].set_ylabel(row["caption"], fontsize=11, color=INK)
        for axis in line:
            axis.set_xticks([])
            axis.set_yticks([])
            axis.spines[:].set_visible(False)
    names = ("Photo", "True defect", *(MODEL_NAMES[model] for model in MODELS))
    for axis, name in zip(axes[0], names, strict=True):
        axis.set_title(name, fontsize=14, color=INK)
    figure.suptitle(
        "Same parts, two methods", fontsize=17, fontweight="bold", color=INK, y=1 - 0.15 / height
    )
    figure.text(
        0.98, 0.15 / height, "More orange = more suspicious", ha="right", fontsize=11, color=INK
    )
    figure.text(0.02, 0.1 / height, CREDIT, fontsize=6.5, color=SOFT_INK)
    figure.subplots_adjust(
        left=0.085,
        right=0.99,
        top=1 - 0.85 / height,
        bottom=0.65 / height,
        wspace=0.04,
        hspace=0.14,
    )
    save(figure, output)


def main() -> None:
    predictions = pd.read_csv(VALIDATION_PREDICTIONS)
    results = pd.read_csv(VALIDATION_RESULTS).set_index(["model", "category"])
    if set(predictions["model"]) != set(MODELS):
        print("The comparison needs both models: run `make autoencoder patchcore` first")
        return
    print(count_verdicts(predictions).to_string(), "\n")
    masks = load_split().set_index("path")["mask_path"]
    device = get_device()
    describer = PatchDescriber().to(device)
    rows = []
    for category, path, defect_type, story in choose_parts(predictions):
        photo = load_image(RAW_DIR / path).unsqueeze(0)
        network = load_trained(category, epochs=100, latent=64).to(device)
        bank = load_bank(category, 0.01, ARTIFACTS_DIR)
        raw_maps = {
            "autoencoder": error_maps(photo, rebuild(network, photo, device)),
            "patchcore": distance_maps(describer, bank, photo, device),
        }
        row = {
            "photo": photo[0].permute(1, 2, 0).numpy(),
            "mask": load_mask(RAW_DIR / masks[path])[0].numpy(),
            "caption": f"{category}, {defect_type.replace('_', ' ')}:\n{story}",
        }
        for model, raw_map in raw_maps.items():
            heat = finish_maps(raw_map, IMAGE_SIZE)[0].numpy()
            result = results.loc[(model, category)]
            same = (predictions["model"] == model) & (predictions["category"] == category)
            labels, scores = (predictions.loc[same, name].to_numpy() for name in ("label", "score"))
            colours = colour_range(
                result["median_score_held_out"], result["threshold"], labels, scores
            )
            saved = predictions.loc[same & (predictions["path"] == path)].iloc[0]
            if not np.isclose(heat.max(), saved["score"], rtol=0.02):
                raise RuntimeError(f"{model} gives a new score for {path}: run it again first")
            row[model] = (heat, colours, bool(saved["alarm"]))
        rows.append(row)
        print(f"{path}: {story.replace(chr(10), ' ')}")
    if device.type == "mps":
        torch.mps.empty_cache()
    output = FIGURES_DIR / "comparison_examples.png"
    plot_side_by_side(rows, output)
    print(f"saved {output}")


if __name__ == "__main__":
    main()

"""The final test: frozen models, frozen thresholds, images never used before. It runs once.

1. Rehearsal: score the validation images again. If the scores differ from the saved ones, the
   models are not the ones we chose, and the script stops before opening the final test.
2. Score the final test images with both models.
3. Save everything, heatmaps included, so errors can be studied without a second run.

Run with: python -m src.final_test
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.autoencoder import error_maps, rebuild
from src.charts import count_alarms, plot_by_defect, plot_results
from src.config import ARTIFACTS_DIR, CATEGORIES, FIGURES_DIR, REPORTS_DIR
from src.device import get_device
from src.evaluation import (
    VALIDATION_PREDICTIONS,
    VALIDATION_RESULTS,
    Images,
    Judgement,
    load_part,
    predictions,
)
from src.metrics import evaluate, finish_maps, image_scores
from src.patchcore import PatchDescriber, distance_maps
from src.run_patchcore import load_bank
from src.split import load_split
from src.train_autoencoder import load_trained

FINAL_RESULTS = REPORTS_DIR / "final_results.csv"
FINAL_PREDICTIONS = REPORTS_DIR / "final_predictions.csv"
MODELS = ("autoencoder", "patchcore")
FindMaps = Callable[[torch.Tensor], torch.Tensor]


def judge_frozen(find_maps: FindMaps, images: Images, threshold: float) -> Judgement:
    """Like `judge`, but the threshold is given: nothing is chosen here."""
    maps = finish_maps(find_maps(images.photos), images.photos.shape[-1]).numpy()
    scores = image_scores(maps)
    return Judgement(evaluate(images.labels, scores, images.masks, maps, threshold), scores, maps)


def check_rehearsal(new: pd.DataFrame, saved: pd.DataFrame, name: str) -> None:
    """Stop if the models do not give the validation scores we know."""
    merged = saved.merge(new, on="path", suffixes=("_saved", "_new"), validate="one_to_one")
    same_images = len(merged) == len(saved) == len(new)
    if not same_images or not np.allclose(merged["score_saved"], merged["score_new"], rtol=0.01):
        raise RuntimeError(
            f"{name}: the saved model does not give the validation scores we know. "
            "The final test was NOT opened."
        )


def load_models(category: str, describer: PatchDescriber, device: torch.device) -> dict:
    """The two frozen models, as functions from photos to raw maps."""
    network = load_trained(category, epochs=100, latent=64)
    bank = load_bank(category, 0.01, ARTIFACTS_DIR)
    if network is None or bank is None:
        raise RuntimeError(f"{category}: a saved model is missing. The final test was NOT opened.")
    network.to(device)
    return {
        "autoencoder": lambda photos: error_maps(photos, rebuild(network, photos, device)),
        "patchcore": lambda photos: distance_maps(describer, bank, photos, device),
    }


def score(
    category: str, part: str, models: dict[str, FindMaps], thresholds: pd.Series
) -> dict[str, tuple[pd.DataFrame, Judgement]]:
    images = load_part(load_split(), category, part, final=part == "test")
    answers = {}
    for model in MODELS:
        judgement = judge_frozen(models[model], images, thresholds[(model, category)])
        table = predictions(images, judgement)
        table.insert(0, "model", model)
        table.insert(1, "category", category)
        answers[model] = (table, judgement)
    return answers


def show(tables: pd.DataFrame, results: pd.DataFrame) -> None:
    columns = ["image_auroc", "pixel_auroc", "defects_caught_pct", "false_alarms_per_100"]
    print(results.set_index(["category", "model"])[columns].round(3).to_string(), "\n")
    for label, name in ((1, "defects caught"), (0, "false alarms")):
        chosen = tables[tables["label"] == label]
        print(f"{name}, all categories")
        print(count_alarms(chosen, ["model"]).round(1).to_string(), "\n")


def main(
    results_file: Path = FINAL_RESULTS,
    predictions_file: Path = FINAL_PREDICTIONS,
    maps_folder: Path = ARTIFACTS_DIR,
    figures: Path = FIGURES_DIR,
) -> None:
    if results_file.exists() or predictions_file.exists():
        print("The final test was already opened. These are the saved results, nothing was run.\n")
        show(pd.read_csv(predictions_file), pd.read_csv(results_file))
        return

    known = pd.read_csv(VALIDATION_PREDICTIONS)
    thresholds = pd.read_csv(VALIDATION_RESULTS).set_index(["model", "category"])["threshold"]
    device = get_device()
    describer = PatchDescriber().to(device)
    models = {category: load_models(category, describer, device) for category in CATEGORIES}

    print("1. Rehearsal on validation")
    for category in CATEGORIES:
        answers = score(category, "validation", models[category], thresholds)
        for model, (table, _) in answers.items():
            saved = known[(known["model"] == model) & (known["category"] == category)]
            check_rehearsal(table, saved, f"{model}, {category}")
        print(f"   {category}: same scores as before", flush=True)

    print("2. Opening the final test")
    tables, results = [], []
    for category in CATEGORIES:
        answers = score(category, "test", models[category], thresholds)
        for model, (table, judgement) in answers.items():
            tables.append(table)
            results.append({"model": model, "category": category, **judgement.results})
            maps_folder.mkdir(exist_ok=True)
            np.save(
                maps_folder / f"final_maps_{model}_{category}.npy",
                judgement.maps.astype(np.float32),
            )
        print(f"   {category}: done", flush=True)
    if device.type == "mps":
        torch.mps.empty_cache()

    print("3. Saving\n")
    all_tables, all_results = pd.concat(tables, ignore_index=True), pd.DataFrame(results)
    all_tables.to_csv(predictions_file, index=False, float_format="%.6g")
    all_results.to_csv(results_file, index=False, float_format="%.6g")
    show(all_tables, all_results)
    for draw_chart, kind in ((plot_results, "results"), (plot_by_defect, "by_defect")):
        output = figures / f"final_{kind}.png"
        draw_chart(all_tables, output, "Final test, images never used before")
        print(f"saved {output}")


if __name__ == "__main__":
    main()

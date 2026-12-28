"""Judge a model on validation data. The autoencoder and PatchCore both go through here."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import CREDIT, FIGURES_DIR, IMAGE_SIZE, RAW_DIR, REPORTS_DIR
from src.data import DefectDataset
from src.metrics import choose_threshold, evaluate, finish_maps, image_scores
from src.viz import Part, plot_heatmaps, plot_scores

# The final test is missing on purpose: only src/final_test.py may open it, once.
OPEN_PARTS = ("fit", "threshold", "validation")
VALIDATION_RESULTS = REPORTS_DIR / "validation_results.csv"
VALIDATION_PREDICTIONS = REPORTS_DIR / "validation_predictions.csv"


@dataclass
class Images:
    """All the images of one part of the split, loaded in memory."""

    photos: torch.Tensor  # (n, 3, size, size)
    masks: np.ndarray  # (n, size, size)
    table: pd.DataFrame

    @property
    def labels(self) -> np.ndarray:
        return self.table["label"].to_numpy()


def load_part(
    split: pd.DataFrame,
    category: str,
    part: str,
    raw_dir: Path = RAW_DIR,
    size: int = IMAGE_SIZE,
    final: bool = False,
) -> Images:
    if part not in OPEN_PARTS and not (final and part == "test"):
        raise ValueError(f"Part {part!r} is not open: choose one of {OPEN_PARTS}")
    dataset = DefectDataset(split, category, part, raw_dir, size)
    items = [dataset[index] for index in range(len(dataset))]
    return Images(
        photos=torch.stack([item["image"] for item in items]),
        masks=torch.cat([item["mask"] for item in items]).numpy(),
        table=dataset.table,
    )


@dataclass
class Judgement:
    """What a model says about the validation images, and how good it is."""

    results: dict[str, float]
    scores: np.ndarray
    maps: np.ndarray


def judge(
    find_maps: Callable[[torch.Tensor], torch.Tensor],
    held_out: Images,
    validation: Images,
    sigma: float = 4.0,
) -> Judgement:
    """Score both groups, choose the threshold on their good parts, measure on validation.

    The good validation parts help choose the threshold, so the false alarms measured here are a
    little optimistic. The honest number comes from the final test.
    """
    size = validation.photos.shape[-1]
    held_out_maps = finish_maps(find_maps(held_out.photos), size, sigma).numpy()
    start = time.perf_counter()
    maps = finish_maps(find_maps(validation.photos), size, sigma).numpy()
    seconds = time.perf_counter() - start

    held_out_scores, scores = image_scores(held_out_maps), image_scores(maps)
    good_scores = scores[validation.labels == 0]
    threshold = choose_threshold(np.concatenate([held_out_scores, good_scores]))
    results = evaluate(validation.labels, scores, validation.masks, maps, threshold)
    # Both groups are good parts the model never learned from: the medians should be similar.
    results["median_score_held_out"] = float(np.median(held_out_scores))
    results["median_score_validation_good"] = float(np.median(good_scores))
    results["ms_per_image"] = 1000 * seconds / len(maps)
    return Judgement(results, scores, maps)


def save_rows(model: str, category: str, rows: pd.DataFrame, path: Path) -> None:
    """Add rows to a table, replacing the older ones for the same model and category."""
    rows = rows.copy()
    rows.insert(0, "model", model)
    rows.insert(1, "category", category)
    if path.exists():
        old = pd.read_csv(path)
        same = (old["model"] == model) & (old["category"] == category)
        rows = pd.concat([old[~same], rows], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = rows.sort_values(["category", "model"], kind="stable")
    rows.to_csv(path, index=False, float_format="%.6g")


def predictions(validation: Images, judgement: Judgement, tolerance: int = 8) -> pd.DataFrame:
    """One row per image: score, alarm, defect size, and whether the model points at the defect.

    `points_at_defect` asks if the most suspicious point is within `tolerance` pixels of the true
    defect. An alarm for the wrong reason is only luck.
    """
    count = len(judgement.maps)
    masks = torch.from_numpy(validation.masks).unsqueeze(1)
    window = 2 * tolerance + 1
    near = torch.nn.functional.max_pool2d(masks, window, stride=1, padding=tolerance)
    worst_point = judgement.maps.reshape(count, -1).argmax(axis=1)
    points_at_defect = near.numpy().reshape(count, -1)[np.arange(count), worst_point] > 0
    return pd.DataFrame(
        {
            "path": validation.table["path"],
            "defect_type": validation.table["defect_type"],
            "label": validation.labels,
            "score": judgement.scores,
            "alarm": judgement.scores > judgement.results["threshold"],
            "defect_area_pct": 100 * validation.masks.reshape(count, -1).mean(axis=1),
            "points_at_defect": points_at_defect,
        }
    )


def save_judgement(model: str, category: str, validation: Images, judgement: Judgement) -> None:
    save_rows(model, category, pd.DataFrame([judgement.results]), VALIDATION_RESULTS)
    save_rows(model, category, predictions(validation, judgement), VALIDATION_PREDICTIONS)


def by_defect_type(validation: Images, judgement: Judgement) -> pd.DataFrame:
    """How many parts of each type raise the alarm."""
    table = validation.table.assign(alarm=judgement.scores > judgement.results["threshold"])
    return table.groupby("defect_type")["alarm"].agg(alarms="sum", parts="size")


def pick_examples(labels: np.ndarray, scores: np.ndarray, threshold: float) -> list[tuple]:
    """Up to four typical cases: the middle one of each group, so nobody hand-picks the best."""
    alarm = scores > threshold
    groups = (
        ("good part, passes", (labels == 0) & ~alarm),
        ("good part, false alarm", (labels == 0) & alarm),
        ("caught", (labels == 1) & alarm),
        ("MISSED", (labels == 1) & ~alarm),
    )
    examples = []
    for name, group in groups:
        positions = np.flatnonzero(group)
        if len(positions):
            ordered = positions[np.argsort(scores[positions])]
            examples.append((name, int(ordered[len(ordered) // 2])))
    return examples


def colour_range(
    typical_good: float, threshold: float, labels: np.ndarray, scores: np.ndarray
) -> tuple[float, float]:
    """Where the heatmap colour starts and where it is full. The same rule suits every model.

    Colour starts at the worst point of a typical good part, and is full at the score of a typical
    caught defect. So a clear defect shows its centre, and a doubtful spot stays pale.
    """
    low = min(typical_good, 0.95 * threshold)
    caught = scores[(labels == 1) & (scores > threshold)]
    high = 2 * threshold - low
    return low, max(high, float(np.median(caught))) if len(caught) else high


def draw(
    model: str,
    title: str,
    category: str,
    validation: Images,
    judgement: Judgement,
    rebuilt: torch.Tensor | None = None,
    folder: Path = FIGURES_DIR,
    source: str = "validation",
) -> list[Path]:
    """Save the score chart and the heatmaps for one model and one category."""
    threshold = judgement.results["threshold"]
    parts = []
    for name, index in pick_examples(validation.labels, judgement.scores, threshold):
        if validation.labels[index]:
            name = f"{validation.table['defect_type'][index].replace('_', ' ')}: {name}"
        parts.append(
            Part(
                photo=validation.photos[index].permute(1, 2, 0).numpy(),
                mask=validation.masks[index],
                heat=judgement.maps[index],
                caption=name,
                rebuilt=None if rebuilt is None else rebuilt[index].permute(1, 2, 0).numpy(),
            )
        )
    heatmaps = folder / f"{model}_{category}_heatmaps.png"
    typical_good = judgement.results["median_score_held_out"]
    low, high = colour_range(typical_good, threshold, validation.labels, judgement.scores)
    plot_heatmaps(parts, heatmaps, low, high, f"{title}: {category}", CREDIT)
    chart = folder / f"{model}_{category}_scores.png"
    plot_scores(
        validation.labels, judgement.scores, threshold, chart, f"{title}: {category} ({source})"
    )
    return [heatmaps, chart]

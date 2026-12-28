"""Turn anomaly maps into scores, and scores into results.

Both models go through these same functions, so the comparison is fair.
An anomaly map gives one number per pixel: the higher, the more suspicious.
"""

import math

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PASS_RATE = 0.95  # share of good parts that must pass without an alarm


def blur(maps: torch.Tensor, sigma: float) -> torch.Tensor:
    """Smooth maps (n, 1, height, width) with a Gaussian: first along rows, then along columns.

    Same result as torchvision's gaussian_blur, which works in one pass with a 25x25 window. On
    the CPU that needed so much memory for a whole batch that it froze an 8 GB Mac.
    """
    radius = math.ceil(3 * sigma)
    steps = torch.arange(-radius, radius + 1, dtype=maps.dtype, device=maps.device)
    weights = torch.exp(-(steps**2) / (2 * sigma**2))
    weights = weights / weights.sum()
    padded = torch.nn.functional.pad(maps, (radius,) * 4, mode="reflect")
    rows = torch.nn.functional.conv2d(padded, weights.view(1, 1, 1, -1))
    return torch.nn.functional.conv2d(rows, weights.view(1, 1, -1, 1))


def finish_maps(maps: torch.Tensor, size: int, sigma: float = 4.0) -> torch.Tensor:
    """Enlarge maps (n, height, width) to the image size and smooth out single-pixel noise."""
    enlarged = torch.nn.functional.interpolate(
        maps.unsqueeze(1), size=(size, size), mode="bilinear", align_corners=False
    )
    if sigma > 0:
        enlarged = blur(enlarged, sigma)
    return enlarged.squeeze(1)


def image_scores(maps: np.ndarray) -> np.ndarray:
    """One score per image: its most suspicious point. One bad spot is enough to reject a part."""
    return maps.reshape(len(maps), -1).max(axis=1)


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """How often a defective item scores higher than a good one: 1 = always, 0.5 = by chance.

    Works for images and for pixels: the arrays are flattened first.
    """
    labels = np.asarray(labels).ravel() > 0
    if labels.all() or not labels.any():
        raise ValueError("AUROC needs both good and defective items")
    return float(roc_auc_score(labels, np.asarray(scores).ravel()))


def choose_threshold(good_scores: np.ndarray, pass_rate: float = PASS_RATE) -> float:
    """Lowest threshold that lets at least `pass_rate` of these good parts pass.

    The alarm rings when score > threshold. Never call this with final test scores.
    """
    ordered = np.sort(np.asarray(good_scores, dtype=float))
    if len(ordered) == 0 or not np.isfinite(ordered).all():
        raise ValueError("Good scores must be present and finite")
    must_pass = math.ceil(pass_rate * len(ordered) - 1e-9)  # guards against rounding noise
    return float(ordered[must_pass - 1])


def wilson_interval(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Plausible range (95%) for a rate measured on few items, both ends from 0 to 1."""
    rate = hits / total
    centre = (rate + z**2 / (2 * total)) / (1 + z**2 / total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    low = 0.0 if hits == 0 else centre - spread
    high = 1.0 if hits == total else centre + spread
    return low, high


def alarm_report(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """The plain-language result: defects caught (%) and false alarms per 100 good parts."""
    defective = np.asarray(labels) > 0
    alarm = np.asarray(scores) > threshold
    report: dict[str, float] = {}
    for name, group in (("defects_caught_pct", defective), ("false_alarms_per_100", ~defective)):
        hits, total = int(alarm[group].sum()), int(group.sum())
        if total == 0:
            raise ValueError("The report needs both good and defective parts")
        low, high = wilson_interval(hits, total)
        report[name] = 100 * hits / total
        report[f"{name}_low"], report[f"{name}_high"] = 100 * low, 100 * high
    return report


def evaluate(
    labels: np.ndarray,
    scores: np.ndarray,
    masks: np.ndarray,
    maps: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """All the results for one model on one category."""
    if np.shape(masks) != np.shape(maps):
        raise ValueError(f"Masks {np.shape(masks)} and maps {np.shape(maps)} do not match")
    return {
        "image_auroc": auroc(labels, scores),
        "pixel_auroc": auroc(masks, maps),
        "threshold": threshold,
        **alarm_report(labels, scores, threshold),
    }

"""Inspect one photo with PatchCore: the logic behind the app, without any graphics.

The alarm level and the colours come from the validation results. Nothing is chosen here.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from src.config import ARTIFACTS_DIR, IMAGE_SIZE
from src.data import image_to_tensor
from src.device import get_device
from src.evaluation import VALIDATION_PREDICTIONS, VALIDATION_RESULTS, colour_range
from src.metrics import finish_maps, image_scores
from src.patchcore import PatchDescriber, distance_maps
from src.run_patchcore import load_bank

BANK_RATIO = 0.01  # the memory bank size used in the final test
HEAT_COLOUR = (31, 94, 255)  # blue, #1F5EFF as in the app
DISPLAY_SIZE = 640
# The highest score in the final test was 2.8 times the alarm level. Far above that, the photo
# probably does not show the product at all.
UNFAMILIAR = 3.0


@dataclass
class Settings:
    """What validation decided for one product."""

    threshold: float
    low: float  # score where the heat colour starts
    high: float  # score where the heat colour is full
    good_ratios: list[float]  # validation scores divided by the threshold
    defective_ratios: list[float]


@dataclass
class Inspection:
    """What the model says about one photo."""

    ratio: float  # score divided by the alarm level: above 1 the alarm rings
    photo: Image.Image
    overlay: Image.Image
    cropped: bool

    @property
    def alarm(self) -> bool:
        return self.ratio > 1

    @property
    def unfamiliar(self) -> bool:
        return self.ratio > UNFAMILIAR


def load_settings(
    category: str,
    results_file: Path = VALIDATION_RESULTS,
    predictions_file: Path = VALIDATION_PREDICTIONS,
) -> Settings:
    results, predictions = pd.read_csv(results_file), pd.read_csv(predictions_file)
    result, rows = (
        table[(table["model"] == "patchcore") & (table["category"] == category)]
        for table in (results, predictions)
    )
    if result.empty or rows.empty:
        raise ValueError(f"No PatchCore validation results for {category!r}")
    threshold = float(result["threshold"].iloc[0])
    labels, scores = rows["label"].to_numpy(), rows["score"].to_numpy()
    low, high = colour_range(
        float(result["median_score_held_out"].iloc[0]), threshold, labels, scores
    )
    good, defective = scores[labels == 0] / threshold, scores[labels == 1] / threshold
    return Settings(threshold, low, high, good.tolist(), defective.tolist())


def make_square(photo: Image.Image) -> tuple[Image.Image, bool]:
    """Turn the photo upright and keep its central square. Also say if something was cut."""
    photo = ImageOps.exif_transpose(photo).convert("RGB")
    side = min(photo.size)
    cropped = max(photo.size) > side
    return (ImageOps.fit(photo, (side, side)) if cropped else photo), cropped


def draw_overlay(photo: Image.Image, heat: np.ndarray, low: float, high: float) -> Image.Image:
    """Grey photo with the suspicious area in colour: more colour = more suspicious."""
    size = (DISPLAY_SIZE, DISPLAY_SIZE)
    strength = np.clip((heat - low) / (high - low), 0, 1) * 0.95 * 255
    alpha = Image.fromarray(strength.astype(np.uint8)).resize(size, Image.Resampling.BILINEAR)
    grey = photo.convert("L").convert("RGB").resize(size, Image.Resampling.LANCZOS)
    return Image.composite(Image.new("RGB", size, HEAT_COLOUR), grey, alpha)


class Inspector:
    """Keep the network and the memory banks loaded, so each photo takes a moment."""

    def __init__(
        self,
        describer: PatchDescriber | None = None,
        device: torch.device | None = None,
        folder: Path = ARTIFACTS_DIR,
    ) -> None:
        self.device = device or get_device()
        self.describer = (describer or PatchDescriber()).to(self.device)
        self.folder = folder
        self.banks: dict[str, torch.Tensor] = {}

    def bank(self, category: str) -> torch.Tensor:
        if category not in self.banks:
            bank = load_bank(category, BANK_RATIO, self.folder)
            if bank is None:
                raise FileNotFoundError(f"No memory bank for {category!r}")
            self.banks[category] = bank
        return self.banks[category]

    def inspect(self, image: Image.Image, category: str, settings: Settings) -> Inspection:
        photo, cropped = make_square(image)
        photos = image_to_tensor(photo).unsqueeze(0)
        maps = distance_maps(self.describer, self.bank(category), photos, self.device)
        heat = finish_maps(maps, IMAGE_SIZE).numpy()
        ratio = float(image_scores(heat)[0]) / settings.threshold
        overlay = draw_overlay(photo, heat[0], settings.low, settings.high)
        shown = photo.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.LANCZOS)
        return Inspection(ratio, shown, overlay, cropped)

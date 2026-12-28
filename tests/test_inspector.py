from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

from src.config import ARTIFACTS_DIR, CATEGORIES, ROOT
from src.evaluation import VALIDATION_PREDICTIONS
from src.inspector import (
    DISPLAY_SIZE,
    HEAT_COLOUR,
    Inspection,
    Inspector,
    Settings,
    draw_overlay,
    load_settings,
    make_square,
)
from src.patchcore import PatchDescriber
from src.run_patchcore import load_bank, save_bank

WEIGHTS_NAME = Wide_ResNet50_2_Weights.IMAGENET1K_V1.url.rsplit("/", 1)[-1]
WEIGHTS = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS_NAME
SETTINGS = Settings(1.0, 0.5, 2.0, [0.8], [1.5])
BLANK = Image.new("RGB", (8, 8))
# Example in the app, and the photo it was copied from.
EXAMPLES = {
    "bottle_contamination": "bottle/test/contamination/008.png",
    "bottle_good": "bottle/test/good/003.png",
    "capsule_crack": "capsule/test/crack/012.png",
    "capsule_good": "capsule/test/good/001.png",
    "pill_contamination": "pill/test/contamination/015.png",
    "pill_chipped": "pill/test/crack/014.png",
    "pill_good": "pill/test/good/004.png",
}


def model_is_ready() -> bool:
    banks = all(load_bank(name, 0.01, ARTIFACTS_DIR) is not None for name in CATEGORIES)
    return banks and WEIGHTS.exists()


def test_settings_come_from_validation():
    for category in CATEGORIES:
        settings = load_settings(category)
        assert 0 < settings.low < settings.threshold < settings.high
        assert max(settings.good_ratios) < max(settings.defective_ratios)
    with pytest.raises(ValueError, match="No PatchCore validation results"):
        load_settings("screw")


def test_alarm_rings_only_above_the_threshold():
    assert not Inspection(1.0, BLANK, BLANK, False).alarm
    assert Inspection(1.01, BLANK, BLANK, False).alarm
    assert not Inspection(2.9, BLANK, BLANK, False).unfamiliar
    assert Inspection(3.1, BLANK, BLANK, False).unfamiliar


def test_make_square():
    photo, cropped = make_square(Image.new("L", (60, 40)))
    assert photo.size == (40, 40) and photo.mode == "RGB" and cropped
    pixels = np.random.default_rng(0).integers(0, 256, (30, 30, 3), dtype=np.uint8)
    photo, cropped = make_square(Image.fromarray(pixels))
    assert np.array_equal(np.array(photo), pixels) and not cropped


def test_make_square_turns_phone_photos_upright():
    photo = Image.new("RGB", (20, 20))
    photo.paste((255, 255, 255), (0, 0, 20, 10))  # white on top
    photo.getexif()[0x0112] = 3  # "the camera was upside down"
    upright = np.array(make_square(photo)[0])
    assert upright[0].max() == 0 and upright[-1].min() == 255


def test_overlay_colours_only_the_suspicious_area():
    heat = np.zeros((224, 224), dtype=np.float32)
    heat[:112] = 5
    overlay = np.array(draw_overlay(Image.new("RGB", (50, 50), (90, 90, 90)), heat, 1, 2))
    assert overlay.shape == (DISPLAY_SIZE, DISPLAY_SIZE, 3)
    assert np.abs(overlay[10, 10].astype(int) - HEAT_COLOUR).max() < 10
    assert (overlay[-10, 10] == 90).all()


def test_inspect_and_missing_bank(tmp_path):
    torch.manual_seed(0)
    describer = PatchDescriber(wide_resnet50_2(weights=None))
    inspector = Inspector(describer, torch.device("cpu"), tmp_path)
    with pytest.raises(FileNotFoundError, match="No memory bank"):
        inspector.inspect(Image.new("RGB", (30, 30)), "bottle", SETTINGS)
    save_bank(torch.rand(5, 1536), "bottle", 0.01, tmp_path)
    result = inspector.inspect(Image.new("RGB", (60, 30)), "bottle", SETTINGS)
    assert result.ratio > 0 and result.cropped
    assert result.photo.size == result.overlay.size == (DISPLAY_SIZE, DISPLAY_SIZE)


@pytest.mark.skipif(not model_is_ready(), reason="needs the memory banks: make patchcore")
def test_app_gives_the_same_scores_as_the_evaluation():
    table = pd.read_csv(VALIDATION_PREDICTIONS)
    saved = table[table["model"] == "patchcore"].set_index("path")
    inspector = Inspector()
    for name, source in EXAMPLES.items():
        category = source.split("/")[0]
        settings = load_settings(category)
        with Image.open(ROOT / "app" / "examples" / f"{name}.png") as photo:
            result = inspector.inspect(photo, category, settings)
        assert result.ratio * settings.threshold == pytest.approx(saved["score"][source], rel=1e-3)
        assert result.alarm == saved["alarm"][source]

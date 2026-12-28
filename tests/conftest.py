import matplotlib
import numpy as np
import pytest
from PIL import Image

matplotlib.use("Agg")  # draw to files only, never open a window


@pytest.fixture
def toy_raw(tmp_path):
    """A tiny fake dataset: category "toy", 20 good training images, 8 good and 9 cracked tests."""
    rng = np.random.default_rng(0)
    raw = tmp_path / "raw"
    for folder, count in (("train/good", 20), ("test/good", 8), ("test/crack", 9)):
        (raw / "toy" / folder).mkdir(parents=True)
        for number in range(count):
            pixels = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(raw / "toy" / folder / f"{number:03}.png")
    (raw / "toy" / "ground_truth" / "crack").mkdir(parents=True)
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:20, 10:20] = 255
    for number in range(9):
        Image.fromarray(mask).save(raw / "toy" / "ground_truth" / "crack" / f"{number:03}_mask.png")
    return raw

import shutil

import numpy as np
from PIL import Image

from src.duplicates import closest_pairs, plot_pairs


def test_copies_are_found_first(toy_raw, tmp_path):
    good = toy_raw / "toy" / "train" / "good"
    shutil.copy(good / "000.png", good / "100.png")  # exact copy
    almost = np.asarray(Image.open(good / "001.png")).copy()
    almost[0, 0] = 255 - almost[0, 0]
    Image.fromarray(almost).save(good / "101.png")  # one pixel changed

    pairs = closest_pairs("toy", toy_raw, top=3)
    assert pairs["identical"].tolist() == [True, False, False]
    assert pairs.loc[0, ["first", "second"]].tolist() == [
        "toy/train/good/000.png",
        "toy/train/good/100.png",
    ]
    assert pairs.loc[1, "second"] == "toy/train/good/101.png"
    assert pairs.loc[2, "difference"] > 10 * pairs.loc[1, "difference"]

    plot_pairs(pairs, tmp_path / "pairs.png", toy_raw)
    assert (tmp_path / "pairs.png").stat().st_size > 0

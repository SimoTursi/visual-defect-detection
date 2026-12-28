import pandas as pd
import pytest

from src.config import ARTIFACTS_DIR, CATEGORIES, RAW_DIR
from src.cover import main, typical_caught


def test_typical_part_is_the_middle_caught_defect():
    rows = []
    for category in CATEGORIES:
        for ratio, label in ((0.5, 1), (1.1, 1), (1.6, 1), (3.0, 1), (1.4, 0)):
            rows.append((category, ratio, label, ratio > 1))
    table = pd.DataFrame(rows, columns=["category", "ratio", "label", "alarm"])
    chosen = typical_caught(table)
    assert chosen["category"].tolist() == list(CATEGORIES)
    assert chosen["ratio"].tolist() == [1.6] * 3


@pytest.mark.skipif(
    not (RAW_DIR.exists() and list(ARTIFACTS_DIR.glob("final_maps_patchcore_*.npy"))),
    reason="needs the dataset and the saved heatmaps",
)
def test_all_pictures_are_drawn(tmp_path):
    main(tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == {"hero.png", "idea.png", "every_part.png"}

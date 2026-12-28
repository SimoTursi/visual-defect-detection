import numpy as np
import pandas as pd
import pytest

from src import cover, error_analysis
from src.error_analysis import add_ratio, plot_gallery


def test_ratio_uses_the_alarm_level_of_each_category():
    predictions = pd.DataFrame({"category": ["bottle", "pill"], "score": [3.0, 3.0]})
    table = add_ratio(predictions, pd.Series({"bottle": 1.5, "pill": 6.0}))
    assert table["ratio"].tolist() == [2.0, 0.5]


def test_gallery_works_with_an_odd_number_of_cases(tmp_path):
    mask = np.zeros((20, 20))
    mask[5:9, 5:9] = 1
    case = {
        "photo": np.full((20, 20, 3), 0.5),
        "mask": mask,
        "heat": mask,
        "colours": (0, 1),
        "title": "toy",
        "note": "note",
    }
    plot_gallery([case] * 3, tmp_path / "gallery.png", "Title", "Subtitle")
    assert (tmp_path / "gallery.png").stat().st_size > 0


@pytest.mark.parametrize("script", [error_analysis, cover])
def test_a_new_copy_of_the_repo_skips_the_heatmap_figures(script, tmp_path, capsys):
    figures, artifacts = tmp_path / "figures", tmp_path / "artifacts"
    figures.mkdir()
    script.main(figures, artifacts)
    assert "Skipped" in capsys.readouterr().out
    assert not list(figures.iterdir())

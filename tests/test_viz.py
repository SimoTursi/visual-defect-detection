import numpy as np

from src.viz import Part, plot_heatmaps, plot_scores


def test_figures_are_saved(tmp_path):
    photo, mask = np.full((20, 20, 3), 0.5), np.zeros((20, 20))
    defect = mask.copy()
    defect[5:10, 5:10] = 1
    parts = [Part(photo, mask, mask, "good"), Part(photo, defect, defect, "defective")]
    plot_heatmaps(parts, tmp_path / "new" / "heat.png", low=0, high=1, title="Test")
    plot_scores([0, 0, 1], [0.1, 0.6, 0.9], 0.5, tmp_path / "scores.png", "Test")
    assert (tmp_path / "new" / "heat.png").stat().st_size > 0
    assert (tmp_path / "scores.png").stat().st_size > 0

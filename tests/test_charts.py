import pandas as pd
import pytest

from src.charts import count_alarms, plot_by_defect, plot_results


@pytest.fixture
def toy_predictions():
    rows = []
    for model, caught in (("autoencoder", 1), ("patchcore", 3)):
        for category in ("bottle", "pill"):
            rows += [(model, category, "good", 0, number == 0) for number in range(10)]
            rows += [(model, category, "crack", 1, number < caught) for number in range(4)]
    return pd.DataFrame(rows, columns=["model", "category", "defect_type", "label", "alarm"])


def test_count_alarms(toy_predictions):
    table = count_alarms(toy_predictions, ["model", "category", "defect_type"])
    row = table.loc[("autoencoder", "pill", "crack")]
    assert (row["alarms"], row["parts"], row["rate"]) == (1, 4, 25)
    assert row["low"] < 25 < row["high"]
    assert table.loc[("patchcore", "pill", "crack"), "rate"] == 75


@pytest.mark.parametrize("models", [["autoencoder"], ["autoencoder", "patchcore"]])
def test_charts_work_with_one_or_two_models(toy_predictions, tmp_path, models):
    chosen = toy_predictions[toy_predictions["model"].isin(models)]
    for draw_chart in (plot_results, plot_by_defect):
        draw_chart(chosen, tmp_path / "chart.png")
        assert (tmp_path / "chart.png").stat().st_size > 0

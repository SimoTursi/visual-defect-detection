import numpy as np
import pandas as pd
import pytest

from src.data import list_images
from src.evaluation import (
    by_defect_type,
    draw,
    judge,
    load_part,
    pick_examples,
    predictions,
    save_rows,
)
from src.split import split_category


@pytest.fixture
def toy_parts(toy_raw):
    split = split_category(list_images("toy", toy_raw))
    return [load_part(split, "toy", part, toy_raw, size=40) for part in ("threshold", "validation")]


def test_final_test_is_closed(toy_raw):
    split = split_category(list_images("toy", toy_raw))
    with pytest.raises(ValueError, match="not open"):
        load_part(split, "toy", "test", toy_raw)


def test_judge_and_figures_with_a_perfect_model(toy_parts, tmp_path):
    held_out, validation = toy_parts
    truth = {len(part.photos): part.masks for part in toy_parts}  # the parts have different sizes

    def perfect_model(photos):
        return 0.1 * photos.mean(dim=1) + photos.new_tensor(truth[len(photos)])

    judgement = judge(perfect_model, held_out, validation, sigma=0)
    assert judgement.results["image_auroc"] == pytest.approx(1)
    assert judgement.results["pixel_auroc"] == pytest.approx(1)
    assert judgement.results["defects_caught_pct"] == 100
    assert by_defect_type(validation, judgement).loc["crack"].tolist() == [4, 4]
    table = predictions(validation, judgement)
    assert table["alarm"].sum() == table["points_at_defect"].sum() == 4
    assert table.loc[table["label"] == 1, "defect_area_pct"].round(3).eq(6.25).all()
    for path in draw(
        "toy", "Toy", "toy", validation, judgement, rebuilt=validation.photos, folder=tmp_path
    ):
        assert path.stat().st_size > 0


def test_examples_are_the_middle_of_each_group():
    labels = np.array([0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.3, 0.1, 0.2, 0.9, 0.7, 0.8, 0.4])
    assert pick_examples(labels, scores, threshold=0.5) == [
        ("good part, passes", 2),
        ("caught", 5),
        ("MISSED", 6),
    ]


def test_results_table_replaces_old_rows(tmp_path):
    path = tmp_path / "results.csv"
    for model, value in (("a", 0.5), ("b", 0.6), ("a", 0.7)):
        save_rows(model, "bottle", pd.DataFrame([{"image_auroc": value}]), path)
    table = pd.read_csv(path).set_index("model")["image_auroc"]
    assert table.to_dict() == {"a": 0.7, "b": 0.6}

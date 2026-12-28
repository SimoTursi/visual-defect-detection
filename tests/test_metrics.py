import numpy as np
import pytest
import torch
from torchvision.transforms.functional import gaussian_blur

from src.metrics import (
    alarm_report,
    auroc,
    blur,
    choose_threshold,
    evaluate,
    finish_maps,
    image_scores,
    wilson_interval,
)


def test_auroc_known_answers():
    labels = [0, 0, 1, 1]
    assert auroc(labels, [1, 2, 3, 4]) == 1.0  # every defect scores higher
    assert auroc(labels, [4, 3, 2, 1]) == 0.0  # exactly the wrong way round
    assert auroc(labels, [1, 1, 1, 1]) == 0.5  # no information
    assert auroc(labels, [1, 3, 2, 4]) == 0.75  # 3 of the 4 good/defective pairs are in order


def test_auroc_needs_both_kinds():
    with pytest.raises(ValueError, match="both"):
        auroc([1, 1], [0.1, 0.2])


@pytest.mark.parametrize("count", [10, 20, 41, 44, 53, 100])
def test_threshold_lets_enough_good_parts_pass_but_not_more_than_needed(count):
    scores = np.random.default_rng(count).permutation(np.arange(count, dtype=float))
    threshold = choose_threshold(scores, 0.95)
    assert (scores <= threshold).mean() >= 0.95
    assert (scores <= threshold - 1).mean() < 0.95  # one step lower would not be enough


def test_alarm_report_known_answer():
    labels = np.array([0] * 10 + [1] * 4)
    scores = np.array([0.1] * 9 + [0.9] + [0.8, 0.7, 0.6, 0.2])
    report = alarm_report(labels, scores, threshold=0.5)
    assert report["defects_caught_pct"] == 75
    assert report["false_alarms_per_100"] == 10
    assert report["false_alarms_per_100_low"] < 10 < report["false_alarms_per_100_high"]


def test_score_equal_to_threshold_passes():
    report = alarm_report(np.array([0, 1]), np.array([0.5, 0.5]), threshold=0.5)
    assert report["false_alarms_per_100"] == report["defects_caught_pct"] == 0


def test_wilson_interval_known_values():
    assert wilson_interval(1, 10) == pytest.approx((0.0179, 0.4042), abs=1e-3)
    low, high = wilson_interval(0, 10)
    assert low == 0 and 0.2 < high < 0.35  # no alarms on 10 parts does not mean never


def test_image_score_is_the_worst_point():
    maps = np.zeros((2, 5, 5))
    maps[1, 2, 3] = 7
    assert image_scores(maps).tolist() == [0, 7]


def test_blur_matches_torchvision():
    maps = torch.rand(2, 1, 40, 50, generator=torch.Generator().manual_seed(0))
    expected = gaussian_blur(maps, kernel_size=13, sigma=2.0)
    assert torch.allclose(blur(maps, sigma=2.0), expected, atol=1e-5)


def test_finish_maps_size_and_position():
    maps = torch.zeros(2, 28, 28)
    maps[1, 7, 21] = 1
    finished = finish_maps(maps, 224)
    assert finished.shape == (2, 224, 224)
    assert finished[0].abs().max() == 0
    row, column = divmod(int(finished[1].argmax()), 224)
    assert abs(row - 59.5) <= 1 and abs(column - 171.5) <= 1  # centre of cell (7, 21)


def test_evaluate_perfect_model_and_wrong_shapes():
    masks = np.zeros((4, 6, 6))
    masks[2:, 1:3, 1:3] = 1
    labels = np.array([0, 0, 1, 1])
    result = evaluate(labels, image_scores(masks), masks, masks, threshold=0.5)
    assert result["image_auroc"] == result["pixel_auroc"] == 1
    assert result["defects_caught_pct"] == 100 and result["false_alarms_per_100"] == 0
    with pytest.raises(ValueError, match="do not match"):
        evaluate(labels, image_scores(masks), masks, masks[:, :3], threshold=0.5)

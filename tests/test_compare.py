import pandas as pd

from src.compare import choose_parts, count_verdicts
from src.evaluation import colour_range


def test_choose_parts_and_counts():
    # (path, autoencoder alarm, patchcore alarm, patchcore score)
    parts = [("a", 0, 1, 5.0), ("b", 0, 1, 7.0), ("c", 0, 1, 6.0), ("d", 1, 0, 1.0), ("e", 0, 0, 2)]
    rows = []
    for path, first, second, score in parts:
        rows.append(("autoencoder", "bottle", "crack", path, 1, bool(first), 0.1))
        rows.append(("patchcore", "bottle", "crack", path, 1, bool(second), score))
    rows.append(("autoencoder", "bottle", "good", "g", 0, True, 0.1))  # good parts are ignored
    rows.append(("patchcore", "bottle", "good", "g", 0, True, 9.0))
    columns = ["model", "category", "defect_type", "path", "label", "alarm", "score"]
    predictions = pd.DataFrame(rows, columns=columns)

    chosen = choose_parts(predictions)
    assert [path for _, path, _, _ in chosen] == ["c", "d", "e"]  # "c" is the middle score
    assert count_verdicts(predictions).to_dict() == {
        "only PatchCore": 3,
        "only the autoencoder": 1,
        "both miss it": 1,
    }


def test_colour_range():
    labels, scores = pd.Series([0, 1, 1, 1]).to_numpy(), pd.Series([1, 3, 5, 9.0]).to_numpy()
    assert colour_range(1.0, 2.0, labels, scores) == (1.0, 5.0)  # typical caught defect
    assert colour_range(1.0, 10.0, labels, scores) == (1.0, 19.0)  # nothing caught

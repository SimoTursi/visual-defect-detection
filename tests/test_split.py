import pytest

from src.config import SAME_PART_PAIRS, SPLIT_FILE
from src.data import list_images
from src.split import load_split, save_once, split_category

PAIR = ("toy/test/crack/002.png", "toy/test/crack/004.png")


def test_sizes(toy_raw):
    counts = split_category(list_images("toy", toy_raw)).groupby(["part", "defect_type"]).size()
    assert counts.to_dict() == {
        ("fit", "good"): 17,
        ("threshold", "good"): 3,
        ("validation", "good"): 4,
        ("validation", "crack"): 4,
        ("test", "good"): 4,
        ("test", "crack"): 5,
    }


def test_same_seed_same_split_and_other_seed_other_split(toy_raw):
    images = list_images("toy", toy_raw)
    assert split_category(images, seed=1).equals(split_category(images, seed=1))
    assert not split_category(images, seed=1).equals(split_category(images, seed=2))


def test_pairs_are_never_separated(toy_raw):
    images = list_images("toy", toy_raw)
    seen = set()
    for seed in range(50):
        split = split_category(images, seed=seed, pairs=[PAIR])
        parts = set(split.loc[split["path"].isin(PAIR), "part"])
        assert len(parts) == 1
        assert (split["part"] == "validation").sum() == 8  # sizes do not change
        seen |= parts
    assert seen == {"validation", "test"}  # the pair can land in either part


def test_existing_split_is_never_replaced(toy_raw, tmp_path):
    images = list_images("toy", toy_raw)
    path = tmp_path / "split.csv"
    assert save_once(split_category(images, seed=1), path) == "created"
    before = path.read_bytes()
    assert "nothing changed" in save_once(split_category(images, seed=1), path)
    with pytest.raises(RuntimeError, match="NOT replaced"):
        save_once(split_category(images, seed=2), path)
    assert path.read_bytes() == before


@pytest.mark.skipif(not SPLIT_FILE.exists(), reason="the real split has not been created yet")
def test_real_split_has_no_leakage():
    split = load_split()
    assert split["path"].is_unique  # each image is in one part only
    assert set(split["part"]) == {"fit", "threshold", "validation", "test"}
    learning = split["part"].isin(["fit", "threshold"])
    assert (split.loc[learning, "label"] == 0).all()
    assert (split.loc[learning, "source"] == "train").all()
    assert (split.loc[~learning, "source"] == "test").all()
    for pair in SAME_PART_PAIRS:
        rows = split[split["path"].isin(pair)]
        assert len(rows) == 2 and rows["part"].nunique() == 1

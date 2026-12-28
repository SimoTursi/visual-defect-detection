import pytest
import torch

from src.data import DefectDataset, list_images
from src.split import split_category


def test_list_images(toy_raw):
    table = list_images("toy", toy_raw)
    assert len(table) == 37
    assert table["label"].sum() == 9
    assert (table.loc[table["label"] == 1, "mask_path"] != "").all()
    assert (table.loc[table["label"] == 0, "mask_path"] == "").all()


def test_missing_mask_is_an_error(toy_raw):
    (toy_raw / "toy" / "ground_truth" / "crack" / "003_mask.png").unlink()
    with pytest.raises(FileNotFoundError, match="Missing mask"):
        list_images("toy", toy_raw)


def test_dataset_shapes_and_values(toy_raw):
    split = split_category(list_images("toy", toy_raw))
    dataset = DefectDataset(split, "toy", "validation", toy_raw, size=20)
    assert len(dataset) == 8
    for item in dataset:
        assert item["image"].shape == (3, 20, 20)
        assert item["image"].dtype == torch.float32
        assert 0 <= item["image"].min() and item["image"].max() <= 1
        assert item["mask"].shape == (1, 20, 20)
        # The toy defect is a 10x10 square in a 40x40 image: 5x5 once the size is halved.
        assert item["mask"].sum() == (25 if item["label"] else 0)


def test_models_only_learn_from_good_images(toy_raw):
    dataset = DefectDataset(split_category(list_images("toy", toy_raw)), "toy", "fit", toy_raw)
    assert all(item["label"] == 0 for item in dataset)


def test_unknown_part_is_an_error(toy_raw):
    with pytest.raises(ValueError, match="No images"):
        DefectDataset(split_category(list_images("toy", toy_raw)), "toy", "wrong", toy_raw)

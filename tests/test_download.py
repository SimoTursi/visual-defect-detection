import tarfile

import pytest

from src.download import count_images, extract, is_complete


def make_archive(tmp_path, folders):
    """Build a tiny fake category archive."""
    source = tmp_path / "source" / "toy"
    for folder in folders:
        (source / folder).mkdir(parents=True)
        (source / folder / "000.png").touch()
    archive = tmp_path / "toy.tar.xz"
    with tarfile.open(archive, "w:xz") as tar:
        tar.add(source, arcname="toy")
    raw = tmp_path / "raw"
    raw.mkdir()
    return archive, raw


def test_extract_and_count(tmp_path):
    folders = ["train/good", "test/good", "test/crack", "test/scratch", "ground_truth/crack"]
    archive, raw = make_archive(tmp_path, folders)
    folder = extract(archive, "toy", raw)
    assert is_complete(folder)
    assert count_images(folder) == {"train_good": 1, "test_good": 1, "test_defective": 2}
    assert [p.name for p in raw.iterdir()] == ["toy"]  # no temporary folders left


def test_incomplete_archive_is_rejected(tmp_path):
    archive, raw = make_archive(tmp_path, ["train/good"])
    with pytest.raises(ValueError, match="expected folders"):
        extract(archive, "toy", raw)
    assert list(raw.iterdir()) == []


def test_existing_folder_is_never_overwritten(tmp_path):
    archive, raw = make_archive(tmp_path, ["train/good", "test/good", "ground_truth/crack"])
    (raw / "toy").mkdir()
    with pytest.raises(FileExistsError):
        extract(archive, "toy", raw)

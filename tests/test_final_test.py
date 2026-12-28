import pandas as pd
import pytest
import torch

import src.final_test as final_test
from src.data import list_images
from src.evaluation import load_part
from src.split import split_category


def test_only_the_final_script_can_open_the_test_part(toy_raw):
    split = split_category(list_images("toy", toy_raw))
    with pytest.raises(ValueError, match="not open"):
        load_part(split, "toy", "test", toy_raw)
    assert len(load_part(split, "toy", "test", toy_raw, size=40, final=True).photos) == 9


def test_rehearsal_accepts_same_scores_and_stops_on_different_ones():
    saved = pd.DataFrame({"path": ["a", "b"], "score": [1.0, 2.0]})
    final_test.check_rehearsal(saved.iloc[::-1], saved, "toy")  # the order does not matter
    with pytest.raises(RuntimeError, match="NOT opened"):
        final_test.check_rehearsal(saved.assign(score=[1.0, 2.1]), saved, "toy")
    with pytest.raises(RuntimeError, match="NOT opened"):
        final_test.check_rehearsal(saved.head(1), saved, "toy")


def fake_project(toy_raw, tmp_path, monkeypatch, wrong=False):
    """The whole script on toy data, with models that measure how bright each pixel is."""
    split = split_category(list_images("toy", toy_raw))

    def brightness(photos):
        return photos.mean(dim=1)

    monkeypatch.setattr(final_test, "CATEGORIES", ("toy",))
    monkeypatch.setattr(final_test, "load_split", lambda: split)
    monkeypatch.setattr(final_test, "PatchDescriber", torch.nn.Identity)
    monkeypatch.setattr(
        final_test, "load_models", lambda *_: dict.fromkeys(final_test.MODELS, brightness)
    )
    monkeypatch.setattr(
        final_test,
        "load_part",
        lambda split, category, part, final=False: load_part(
            split, category, part, toy_raw, size=40, final=final
        ),
    )
    thresholds = pd.Series(0.5, pd.MultiIndex.from_product([final_test.MODELS, ["toy"]]))
    known = [t for t, _ in final_test.score("toy", "validation", {
        m: brightness for m in final_test.MODELS}, thresholds).values()]  # fmt: skip
    table = pd.concat(known)
    if wrong:
        table["score"] *= 1.5
    table.to_csv(tmp_path / "known.csv", index=False)
    rows = [{"model": m, "category": "toy", "threshold": 0.5} for m in final_test.MODELS]
    pd.DataFrame(rows).to_csv(tmp_path / "thresholds.csv", index=False)
    monkeypatch.setattr(final_test, "VALIDATION_PREDICTIONS", tmp_path / "known.csv")
    monkeypatch.setattr(final_test, "VALIDATION_RESULTS", tmp_path / "thresholds.csv")
    # The charts only know the real categories.
    for name in ("plot_results", "plot_by_defect"):
        monkeypatch.setattr(final_test, name, lambda *_: None)
    return tmp_path / "results.csv", tmp_path / "predictions.csv", tmp_path / "maps", tmp_path


def test_it_runs_once(toy_raw, tmp_path, monkeypatch, capsys):
    files = fake_project(toy_raw, tmp_path, monkeypatch)
    final_test.main(*files)
    table = pd.read_csv(files[1])
    assert len(table) == 18  # 9 final test images for each of the 2 models
    assert len(list(files[2].glob("*.npy"))) == 2
    before = files[1].read_bytes()
    monkeypatch.setattr(final_test, "score", None)  # a second scoring would crash
    final_test.main(*files)
    assert "already opened" in capsys.readouterr().out
    assert files[1].read_bytes() == before


def test_wrong_models_never_open_the_test(toy_raw, tmp_path, monkeypatch):
    files = fake_project(toy_raw, tmp_path, monkeypatch, wrong=True)
    with pytest.raises(RuntimeError, match="NOT opened"):
        final_test.main(*files)
    assert not files[0].exists() and not files[1].exists() and not files[2].exists()

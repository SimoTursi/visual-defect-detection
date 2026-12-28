import pandas as pd
import torch

from src.coreset_test import OPTIONS, choose, missing_runs, plot


def test_choose_sizes_and_repeatability():
    short = torch.rand(1000, 8, generator=torch.Generator().manual_seed(0))
    for method, ratio, seeds in OPTIONS.values():
        chosen = choose(short, method, ratio, seeds[0], rest=0)
        assert len(set(chosen.tolist())) == len(chosen) == round(1000 * ratio)
        assert torch.equal(chosen, choose(short, method, ratio, seeds[0], rest=0.1))


def test_finished_runs_are_skipped():
    done = pd.DataFrame(
        [("bottle", "careful 1%", 42), ("pill", "careful 10%", 42)],
        columns=["category", "option", "seed"],
    )
    todo = missing_runs(done, "bottle")
    assert len(todo) == 6
    assert ("careful 1%", 42) not in todo and ("careful 10%", 42) in todo


def test_plot(tmp_path):
    rows = [
        (category, option, seed, 25 + seed % 3, 31)
        for category in ("bottle", "pill")
        for option, (_, _, seeds) in OPTIONS.items()
        for seed in seeds
    ]
    columns = ["category", "option", "seed", "defects_caught", "defects"]
    plot(pd.DataFrame(rows, columns=columns), tmp_path / "chart.png")
    assert (tmp_path / "chart.png").stat().st_size > 0

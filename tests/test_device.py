import pytest
import torch

from src.device import (
    get_device,
    resnet_step,
    seconds_per_step,
    small_workload,
    training_step,
)


def test_device_is_supported():
    assert get_device().type in {"mps", "cpu"}


def test_workload_is_reproducible_and_valid():
    first = small_workload(torch.device("cpu"))
    second = small_workload(torch.device("cpu"))
    assert first.shape == (1000,)
    assert torch.isfinite(first).all()
    assert torch.equal(first, second)


@pytest.mark.parametrize("build", [resnet_step, training_step])
def test_benchmark_steps_run_on_the_chosen_device(build):
    device = get_device()
    assert seconds_per_step(build(device, batch_size=1), device, repeats=1) > 0

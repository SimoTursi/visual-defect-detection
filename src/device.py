"""Choose the device (Mac GPU or CPU) and check that it can be trusted.

Run with: python -m src.device
"""

import time
from collections.abc import Callable

import torch
from torchvision.models import wide_resnet50_2

from src.config import IMAGE_SIZE, SEED


def get_device() -> torch.device:
    """Return the Mac GPU ("mps") if available, otherwise the CPU."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def small_workload(device: torch.device) -> torch.Tensor:
    """Run the two operations this project relies on, with the same random input every time.

    1. Convolutions: used by the autoencoder and by ResNet.
    2. Nearest-neighbour distances: used by PatchCore.
    """
    torch.manual_seed(SEED)
    images = torch.randn(4, 3, IMAGE_SIZE, IMAGE_SIZE)
    network = torch.nn.Sequential(
        torch.nn.Conv2d(3, 64, 3, stride=4, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(64, 128, 3, stride=2, padding=1),
    )
    with torch.no_grad():
        features = network.to(device)(images.to(device))
        patches = features.permute(0, 2, 3, 1).reshape(-1, 128)
        distances = torch.cdist(patches[:1000], patches[1000:])
        return distances.min(dim=1).values.cpu()  # .cpu() also waits for the GPU to finish


def resnet_step(device: torch.device, batch_size: int = 4) -> Callable[[], object]:
    """PatchCore's heavy part: one pass through WideResNet50.

    Random weights are enough here: they take the same time as the pretrained ones.
    """
    network = wide_resnet50_2(weights=None).eval().to(device)
    images = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)

    def step() -> torch.Tensor:
        with torch.no_grad():
            return network(images)

    return step


def training_step(device: torch.device, batch_size: int = 8) -> Callable[[], object]:
    """The autoencoder's heavy part: one training step of a small encoder-decoder."""
    network = torch.nn.Sequential(
        torch.nn.Conv2d(3, 32, 4, stride=2, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(32, 64, 4, stride=2, padding=1),
        torch.nn.ReLU(),
        torch.nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
        torch.nn.ReLU(),
        torch.nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
    ).to(device)
    optimizer = torch.optim.Adam(network.parameters())
    images = torch.rand(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)

    def step() -> None:
        optimizer.zero_grad()
        torch.nn.functional.mse_loss(network(images), images).backward()
        optimizer.step()

    return step


def seconds_per_step(step: Callable[[], object], device: torch.device, repeats: int = 10) -> float:
    """Average time of one step. Networks and images are prepared before the clock starts."""

    def wait() -> None:
        if device.type == "mps":
            torch.mps.synchronize()  # the GPU works in the background: wait until it is done

    for _ in range(3):  # warm-up: the first runs are always slower
        step()
    wait()
    start = time.perf_counter()
    for _ in range(repeats):
        step()
    wait()
    return (time.perf_counter() - start) / repeats


def main() -> None:
    cpu, chosen = torch.device("cpu"), get_device()
    print(f"PyTorch {torch.__version__}, chosen device: {chosen}")
    devices = [cpu] if chosen.type == "cpu" else [cpu, chosen]
    workloads = {
        "WideResNet50, 4 images": resnet_step,
        "autoencoder training step, 8 images": training_step,
    }
    for name, build in workloads.items():
        for device in devices:
            milliseconds = 1000 * seconds_per_step(build(device), device)
            print(f"{name} on {device}: {milliseconds:.0f} ms")
    if chosen.type == "mps":
        gap = (small_workload(cpu) - small_workload(chosen)).abs().max().item()
        print(f"largest difference between cpu and mps results: {gap:.6f}")
        print("Results agree" if gap < 1e-2 else "WARNING: results differ, prefer the cpu")


if __name__ == "__main__":
    main()

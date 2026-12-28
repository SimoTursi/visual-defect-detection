"""PatchCore, written from scratch (method: Roth et al., 2022, https://arxiv.org/abs/2106.08265).

1. A network already trained on everyday photos describes each area (patch) of the image.
2. The descriptions of good patches are stored: this is the memory bank.
3. For a new part, each patch looks for its most similar good patch. The distance is its score:
   far from everything seen in good parts = suspicious.

Nothing is trained here. The memory bank is reduced to its most varied patches (the coreset).
"""

import time
from collections.abc import Iterator

import torch
from torch import nn
from torchvision.models import ResNet, Wide_ResNet50_2_Weights, wide_resnet50_2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SEARCH_CHUNK = 1024  # patches compared at once, to keep memory low


class PatchDescriber(nn.Module):
    """Turn each photo into a grid of patch descriptions, using a frozen WideResNet50.

    A 224x224 photo gives 28x28 = 784 patches with 1,536 numbers each: 512 from layer 2 (small
    details) and 1,024 from layer 3 (larger shapes). The last layers are skipped: they are about
    the classes of everyday objects.
    """

    def __init__(self, network: ResNet | None = None) -> None:
        super().__init__()
        network = network or wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.start = nn.Sequential(
            network.conv1, network.bn1, network.relu, network.maxpool, network.layer1
        )
        self.layer2, self.layer3 = network.layer2, network.layer3
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, photos: torch.Tensor) -> torch.Tensor:
        """(n, 3, height, width) photos from 0 to 1 become (n, rows, columns, 1536)."""
        fine = self.layer2(self.start((photos - self.mean) / self.std))
        coarse = self.layer3(fine)
        # Each patch also looks at its neighbours, so small shifts of the part matter less.
        fine, coarse = (nn.functional.avg_pool2d(x, 3, stride=1, padding=1) for x in (fine, coarse))
        coarse = nn.functional.interpolate(
            coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False
        )
        return torch.cat([fine, coarse], dim=1).permute(0, 2, 3, 1)


def describe(
    describer: PatchDescriber, photos: torch.Tensor, device: torch.device, batch_size: int = 8
) -> Iterator[torch.Tensor]:
    """Describe a few photos at a time. Nothing is kept, so memory stays low."""
    for batch in photos.split(batch_size):
        yield describer(batch.to(device))


def choose_coreset(patches: torch.Tensor, count: int, seed: int, rest: float = 0.0) -> torch.Tensor:
    """Pick `count` patches that cover all the others as well as possible.

    Greedy rule: always add the patch that is farthest from the ones already chosen. Rare but
    normal patches survive, while thousands of near-identical ones (background) are dropped.
    `rest` adds short pauses, as a share of the working time, so the computer stays usable.
    """
    if not 0 < count <= len(patches):
        raise ValueError(f"Cannot choose {count} patches out of {len(patches)}")
    generator = torch.Generator().manual_seed(seed)
    newest = torch.randint(len(patches), (1,), generator=generator).to(patches.device)
    chosen = [newest]
    distance = ((patches - patches[newest]) ** 2).sum(dim=1)
    start = time.perf_counter()
    for step in range(1, count):
        newest = distance.argmax().view(1)
        chosen.append(newest)
        distance = torch.minimum(distance, ((patches - patches[newest]) ** 2).sum(dim=1))
        if rest and step % 200 == 0:
            distance[0].item()  # wait for the GPU to finish the work so far
            time.sleep(rest * (time.perf_counter() - start))
            start = time.perf_counter()
    return torch.cat(chosen).cpu()


def short_descriptions(
    describer: PatchDescriber,
    photos: torch.Tensor,
    device: torch.device,
    seed: int = 42,
    short_size: int = 128,
) -> torch.Tensor:
    """A short version of every patch: a random projection, which roughly preserves distances."""
    generator = torch.Generator().manual_seed(seed)
    projection, short = None, []
    for grid in describe(describer, photos, device):
        patches = grid.flatten(0, 2)
        if projection is None:
            projection = torch.randn(patches.shape[1], short_size, generator=generator)
            projection = (projection / short_size**0.5).to(device)
        short.append(patches @ projection)
    return torch.cat(short)


def collect(
    describer: PatchDescriber, photos: torch.Tensor, device: torch.device, chosen: torch.Tensor
) -> torch.Tensor:
    """Full descriptions of the chosen patches only: (patches, 1536)."""
    chosen = chosen.sort().values
    bank, first = [], 0
    for grid in describe(describer, photos, device):
        patches = grid.flatten(0, 2)
        here = chosen[(chosen >= first) & (chosen < first + len(patches))] - first
        bank.append(patches[here.to(device)].cpu())
        first += len(patches)
    return torch.cat(bank)


def build_bank(
    describer: PatchDescriber,
    photos: torch.Tensor,
    device: torch.device,
    ratio: float = 0.01,
    seed: int = 42,
) -> torch.Tensor:
    """Memory bank with the chosen share of the good patches.

    The photos are described twice: first in short form, to choose the coreset, then in full for
    the chosen patches only. Keeping everything would need about 1 GB, too much for an 8 GB
    computer.
    """
    short = short_descriptions(describer, photos, device, seed)
    chosen = choose_coreset(short, max(1, round(ratio * len(short))), seed)
    del short
    return collect(describer, photos, device, chosen)


def nearest_distance(patches: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    """Distance from each patch to its most similar patch in the bank."""
    return torch.cat(
        [torch.cdist(chunk, bank).min(dim=1).values for chunk in patches.split(SEARCH_CHUNK)]
    )


def distance_maps(
    describer: PatchDescriber, bank: torch.Tensor, photos: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """One anomaly map per photo, with one value per patch: (n, 28, 28) for 224x224 photos."""
    bank = bank.to(device)
    maps = []
    for grid in describe(describer, photos, device):
        maps.append(nearest_distance(grid.flatten(0, 2), bank).view(grid.shape[:3]).cpu())
    return torch.cat(maps)

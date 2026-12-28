"""Baseline model: a convolutional autoencoder.

It squeezes a photo into few numbers and rebuilds it. It only ever sees good parts, so a defect
should be rebuilt badly: where the rebuilt photo differs from the real one, something is wrong.
"""

import time

import torch
from torch import nn


def down(inputs: int, outputs: int) -> nn.Sequential:
    """Halve height and width."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel_size=4, stride=2, padding=1),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
    )


def up(inputs: int, outputs: int) -> nn.Sequential:
    """Double height and width."""
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(inputs, outputs, kernel_size=3, padding=1),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
    )


class Autoencoder(nn.Module):
    """A 224x224 photo (150,528 numbers) becomes 7x7x`latent` numbers and is then rebuilt.

    `latent` is the key setting: too small and good parts come out blurred, too large and the
    network can copy anything, defects included.
    """

    def __init__(self, latent: int = 64) -> None:
        super().__init__()
        self.latent = latent
        self.encoder = nn.Sequential(
            down(3, 32), down(32, 64), down(64, 128), down(128, 128),
            nn.Conv2d(128, latent, kernel_size=4, stride=2, padding=1),
        )  # fmt: skip
        self.decoder = nn.Sequential(
            up(latent, 128), up(128, 128), up(128, 64), up(64, 32), up(32, 32),
            nn.Conv2d(32, 3, kernel_size=3, padding=1), nn.Sigmoid(),
        )  # fmt: skip

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(images))


def train(
    images: torch.Tensor,
    unseen: torch.Tensor,
    device: torch.device,
    epochs: int = 100,
    latent: int = 64,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    seed: int = 42,
    rest: float = 0.0,
) -> tuple[Autoencoder, list[dict[str, float]]]:
    """Train on good photos only. `unseen` good photos are only watched, never learned from.

    If the error keeps falling on `images` but rises on `unseen`, the network is memorising.
    `rest` is a pause after each step, as a share of its duration. It leaves the GPU free to draw
    the screen. It makes training slower but does not change the result.
    """
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = Autoencoder(latent).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(images), generator=order).split(batch_size):
            start = time.perf_counter()
            photos = images[batch].to(device)
            loss = nn.functional.mse_loss(model(photos), photos)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)  # .item() waits for the GPU to finish
            time.sleep(rest * (time.perf_counter() - start))
        rebuilt = rebuild(model, unseen, device, batch_size)
        history.append(
            {
                "epoch": epoch,
                "error_learned": total / len(images),
                "error_unseen": nn.functional.mse_loss(rebuilt, unseen).item(),
            }
        )
        if epoch == 1 or epoch % 10 == 0:
            last = history[-1]
            print(
                f"epoch {epoch:3}: error on learned photos {last['error_learned']:.5f}, "
                f"on unseen good photos {last['error_unseen']:.5f}",
                flush=True,
            )
    return model.eval(), history


@torch.no_grad()
def rebuild(
    model: Autoencoder, images: torch.Tensor, device: torch.device, batch_size: int = 16
) -> torch.Tensor:
    model.eval()
    return torch.cat([model(batch.to(device)).cpu() for batch in images.split(batch_size)])


def error_maps(images: torch.Tensor, rebuilt: torch.Tensor) -> torch.Tensor:
    """Squared difference per pixel, averaged over the three colours: (n, height, width)."""
    return ((images - rebuilt) ** 2).mean(dim=1)

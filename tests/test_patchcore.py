import pytest
import torch
from torchvision.models import wide_resnet50_2

from src.patchcore import (
    PatchDescriber,
    build_bank,
    choose_coreset,
    describe,
    distance_maps,
    nearest_distance,
)
from src.run_patchcore import load_bank, save_bank

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def describer():
    torch.manual_seed(0)
    return PatchDescriber(wide_resnet50_2(weights=None))  # random weights: no download in tests


def test_describer_shape_and_frozen(describer):
    assert describer(torch.rand(1, 3, 224, 224)).shape == (1, 28, 28, 1536)
    assert not any(weight.requires_grad for weight in describer.parameters())
    assert not describer.training


def test_coreset_covers_every_group():
    centres = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [50.0, 50.0]])
    # Three crowded groups and a single rare patch: one of each must be chosen.
    patches = torch.cat([centres[:3].repeat_interleave(100, 0), centres[3:]])
    patches[:300] += 0.1 * torch.rand(300, 2, generator=torch.Generator().manual_seed(0))
    for seed in range(5):
        chosen = choose_coreset(patches, 4, seed)
        groups = torch.cdist(patches[chosen], centres).argmin(dim=1)
        assert sorted(groups.tolist()) == [0, 1, 2, 3]
        assert torch.equal(chosen, choose_coreset(patches, 4, seed))


def test_coreset_rejects_impossible_sizes():
    with pytest.raises(ValueError, match="Cannot choose"):
        choose_coreset(torch.rand(3, 2), 4, seed=0)


def test_nearest_distance_known_answer():
    bank = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    patches = torch.tensor([[3.0, 4.0], [10.0, 1.0], [0.0, 0.0]]).repeat(1000, 1)  # many chunks
    assert torch.allclose(nearest_distance(patches, bank)[:3], torch.tensor([5.0, 1.0, 0.0]))
    assert len(nearest_distance(patches, bank)) == 3000


def test_bank_holds_real_patches_of_the_photos(describer):
    photos = torch.rand(10, 3, 64, 64, generator=torch.Generator().manual_seed(0))
    bank = build_bank(describer, photos, CPU, ratio=0.1)
    assert bank.shape == (64, 1536)  # 10 photos x 8 x 8 patches x 10%
    everything = torch.cat([grid.flatten(0, 2) for grid in describe(describer, photos, CPU)])
    matches = torch.cdist(bank, everything, compute_mode="donot_use_mm_for_euclid_dist")
    assert matches.min(dim=1).values.max() < 1e-4
    assert len(set(matches.argmin(dim=1).tolist())) == 64  # no patch is stored twice


def test_defect_is_far_from_the_bank(describer):
    good = torch.full((4, 3, 128, 128), 0.5)
    good += 0.02 * torch.rand(good.shape, generator=torch.Generator().manual_seed(0))
    bank = build_bank(describer, good[:3], CPU, ratio=0.2)
    broken = good[3:].clone()
    broken[:, :, 16:48, 80:112] = 0
    normal, defect = (distance_maps(describer, bank, x, CPU)[0] for x in (good[3:], broken))
    assert defect.max() > 3 * normal.max()
    row, column = divmod(int(defect.argmax()), 16)
    assert 1 <= row <= 6 and 9 <= column <= 14  # the defect covers rows 2-5, columns 10-13


def test_saved_bank_is_reused_only_with_the_same_settings(tmp_path):
    bank = torch.rand(5, 3)
    save_bank(bank, "toy", 0.01, tmp_path)
    assert torch.equal(load_bank("toy", 0.01, tmp_path), bank)
    assert load_bank("toy", 0.1, tmp_path) is None
    assert load_bank("other", 0.01, tmp_path) is None

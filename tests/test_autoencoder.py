import torch

from src.autoencoder import Autoencoder, error_maps, rebuild, train
from src.train_autoencoder import load_trained, save_trained

CPU = torch.device("cpu")


def striped_photos(count):
    """Simple "good parts": vertical stripes with small brightness changes."""
    stripes = (torch.arange(64) // 8 % 2).float().expand(3, 64, 64)
    brightness = torch.linspace(0.5, 0.7, count).view(-1, 1, 1, 1)
    return stripes * brightness + 0.1


def test_shapes_and_value_range():
    photos = torch.rand(2, 3, 224, 224)
    model = Autoencoder(latent=16).eval()
    assert model.encoder(photos).shape == (2, 16, 7, 7)
    rebuilt = model(photos)
    assert rebuilt.shape == photos.shape
    assert rebuilt.min() >= 0 and rebuilt.max() <= 1


def test_error_map_known_answer():
    photos = torch.zeros(1, 3, 4, 4)
    rebuilt = photos.clone()
    rebuilt[0, 0, 1, 2] = 0.6  # one colour of one pixel is wrong: 0.36 / 3 = 0.12
    maps = error_maps(photos, rebuilt)
    assert maps.shape == (1, 4, 4)
    assert torch.isclose(maps[0, 1, 2], torch.tensor(0.12))
    assert torch.isclose(maps.sum(), torch.tensor(0.12))


def test_training_learns_and_finds_a_defect():
    photos = striped_photos(16)
    model, history = train(photos, photos[:4], CPU, epochs=25, latent=8, batch_size=8)
    assert history[-1]["error_learned"] < history[0]["error_learned"] / 3
    broken = photos[:1].clone()
    broken[:, :, 20:30, 20:30] = 1 - broken[:, :, 20:30, 20:30]
    maps = error_maps(broken, rebuild(model, broken, CPU))[0]
    assert maps[20:30, 20:30].mean() > 5 * maps[40:, 40:].mean()


def test_same_seed_same_model_even_with_pauses():
    photos = striped_photos(4)
    first, _ = train(photos, photos, CPU, epochs=2, latent=4, seed=1)
    second, _ = train(photos, photos, CPU, epochs=2, latent=4, seed=1, rest=0.1)
    assert torch.equal(rebuild(first, photos, CPU), rebuild(second, photos, CPU))


def test_saved_model_is_reused_only_with_the_same_settings(tmp_path):
    photos = striped_photos(4)
    model, history = train(photos, photos, CPU, epochs=2, latent=4)
    save_trained(model, history, "toy", tmp_path)
    loaded = load_trained("toy", epochs=2, latent=4, folder=tmp_path)
    assert torch.equal(rebuild(model, photos, CPU), rebuild(loaded, photos, CPU))
    assert load_trained("toy", epochs=3, latent=4, folder=tmp_path) is None
    assert load_trained("toy", epochs=2, latent=8, folder=tmp_path) is None
    assert load_trained("other", epochs=2, latent=4, folder=tmp_path) is None

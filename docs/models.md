# Models

Both models learn from good parts only and give each part a heatmap and a score: its most suspicious point.

- **Autoencoder (baseline):** squeezes a 224x224 photo into 3,136 numbers and rebuilds it. The score is the rebuilding error. Trained from scratch for 100 rounds per category, about 3 to 6 minutes each on a Mac M2.
- **PatchCore:** describes 784 areas of each photo with a WideResNet50 already trained on everyday photos (ImageNet), and measures how far each area is from a stored collection of good ones, the memory bank. We keep 1% of the good areas, the most varied: 1,396 to 1,780 per category, about 10 MB. Written from scratch in [src/patchcore.py](../src/patchcore.py), after [Roth et al., 2022](https://arxiv.org/abs/2106.08265). Results: [report](../reports/patchcore_vs_autoencoder.md).
  - *Why 1%:* on validation, a random 1% caught far fewer defects (97 to 100 of 152, against 137 to 141), and a careful 10% caught no more (136) at twice the time per photo.
  - *Simplification:* the score is the worst point of the map, as for the autoencoder. The paper adds a small correction.
  - *Weights:* `IMAGENET1K_V1` from torchvision, not included in this repo. Torchvision's code is BSD-3, but it warns that pretrained weights may carry terms from their training data. Check the ImageNet terms before any commercial use.

# Validation

How we make sure the results are honest.

| Part | Comes from | Used for |
|---|---|---|
| `fit` | 85% of the good training images | the only images the models learn from |
| `threshold` | the other 15% | choosing the alert threshold |
| `validation` | half of the test images | every choice: settings and threshold |
| `test` | the other half | the final result, used once at the end |

- **One split:** each defect type is divided in half, with a fixed seed. The result is saved in `data/processed/split.csv` and the code refuses to replace it.
- **Duplicates:** no two photos are identical. Two pairs appear to show the same part twice, so each pair stays together. The check would miss the same part photographed in another position.
- **Threshold:** the lowest value that lets at least 95% of the good parts in `threshold` and `validation` pass. An alarm rings above it.
- **Same rules for both models:** the autoencoder and PatchCore are scored by the same code, `src/metrics.py`.
- **Known limit:** the final test has only 10 to 13 good images per category, so the false alarm rate will be a rough estimate.

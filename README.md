# Visual defect detection on industrial products

**It learned only from photos of good parts, then caught 153 of 161 defective ones (95%) and showed where the problem was.** It also stopped 5 of 35 good parts by mistake (14%), more than the 5% I aimed for. A simple baseline model caught 45% of the same defects.

![Three defective parts and what the model marked as suspicious](reports/figures/hero.png)

*Typical cases, not the best ones: for each product, the caught defect with the middle score in the final test.*

## The problem

On a production line, defects are rare and rarely look the same twice, so there are few examples to learn from. Good parts are easy to photograph. This project learns what "good" looks like and marks anything different.

It is meant for a quality engineer who wants to know which parts to check, and where to look. The two possible mistakes have different costs: a missed defect reaches the customer, a false alarm wastes a good part.

![The idea in three steps](reports/figures/idea.png)

## Results

Final test on 196 photos the models had never seen, run once, with models and alarm levels already fixed.

| | Autoencoder (baseline) | PatchCore |
|---|---|---|
| **Defective parts caught** | 73 of 161 (45%) | **153 of 161 (95%)** |
| **Good parts stopped by mistake** | **2 of 35 (6%)** | 5 of 35 (14%) |
| Finds the defective part (mean image AUROC) | 0.82 | **0.98** |
| Finds the defective area (mean pixel AUROC) | 0.92 | **0.98** |

*AUROC measures how well good and defective are told apart: 1 is perfect, 0.5 is guessing.*

![Defects caught and false alarms for each product](reports/figures/final_results.png)

- **PatchCore catches far more defects on all three products:** 32 of 32 bottles, 69 of 73 pills, 52 of 56 capsules.
- **It has more false alarms than planned.** The alarm level was set with only 41 to 53 good parts per product, which is probably too few. With 35 good parts in the test, the true rate could be anywhere from 6% to 29%.
- **The 8 missed defects** are mostly chipped pill edges and faint scratches. All scored just below the alarm level.

**My conclusion:** useful today as a first filter that sends parts to a person. Not ready to reject parts alone.

More: [one-page summary](reports/summary.md) in plain words, [final report](reports/final_report.md) with every mistake shown, and [comparison of the two models](reports/patchcore_vs_autoencoder.md).

## How it works

1. **Baseline:** an autoencoder, a small network trained to redraw good parts. Where it redraws badly, the part is suspicious.
2. **PatchCore:** a network already trained on everyday photos describes 784 small areas of each image. A memory keeps the most varied 1% of the areas seen in good parts. In a new photo, an area far from everything in memory is suspicious. I wrote it from scratch in PyTorch, following [Roth et al., 2022](https://arxiv.org/abs/2106.08265).

PatchCore needs no training: its memory takes under 20 seconds per product to build and about 10 MB to store. Checking a photo takes about 20 ms on a Mac M2 with 8 GB of memory.

**Keeping the results honest:** the models learn only from good training photos. The test photos were split once: one half for every choice, the other half for a single final test. Both models are scored by the same code. Details: [validation.md](docs/validation.md).

## Skills shown

| Skill | Where |
|---|---|
| Computer vision with PyTorch: a published method written from scratch | [patchcore.py](src/patchcore.py) |
| Training a neural network | [autoencoder.py](src/autoencoder.py), [train_autoencoder.py](src/train_autoencoder.py) |
| Fair evaluation: no data leakage, alarm level, uncertainty | [split.py](src/split.py), [metrics.py](src/metrics.py), [final_test.py](src/final_test.py) |
| Error analysis | [error_analysis.py](src/error_analysis.py), [final report](reports/final_report.md) |
| Working within limits: 8 GB of memory, no NVIDIA GPU | [coreset_test.py](src/coreset_test.py), [models.md](docs/models.md) |
| A demo app in Streamlit | [app.py](app/app.py), [inspector.py](src/inspector.py) |
| Automatic tests | [tests/](tests) |

## Try it

You need Python 3.11. The project was built and tested on a Mac.

```bash
make setup      # create the environment and install the libraries
make data       # download the three products from MVTec
make patchcore  # build the model's memory from the good parts
make app        # open the app in the browser
```

In the app you choose a product, pick an example or upload a photo, and see the score, the verdict and the suspicious area. `make test` runs the tests. `make all` repeats the whole project, training included; it shows the saved results of the final test, which is never run twice.

## Limits

- **A clean benchmark:** fixed camera, aligned parts, good light. A real line is harder, and I have not tested one.
- **Few good parts in the test (35),** so the false alarm rate is a rough estimate.
- **Three products only,** each with its own memory and alarm level.

## Next steps

1. Set the alarm level with a few hundred good parts per product.
2. Ignore the background, which caused one of the false alarms.
3. Look more closely at the edges, where chipped pills were missed.

Each change needs new photos to be judged fairly, because this final test has now been used.

## Licences

- **Code:** [MIT](LICENSE).
- **Images:** they come from [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (Bergmann et al.) and are **not** covered by the MIT licence. The figures and example photos that show them are shared under the dataset's own licence, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), for non-commercial use only. The dataset itself is not in this repo.
- **Pretrained network:** downloaded from torchvision, not included here. Check its terms before any commercial use: see [models.md](docs/models.md).

This is a non-commercial portfolio project. More on the data: [data.md](docs/data.md).

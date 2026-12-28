# PatchCore against the simple method

**In short:** PatchCore caught 141 of 152 defective parts (93%). The simple method, on the same parts, caught 56 (37%). Each wrongly stopped 1 good part of 34. PatchCore is our choice for all three products.

These are validation results, used to make choices. The final test is still untouched.

## How it works

PatchCore does not learn to draw. It uses a network already trained on everyday photos to describe small areas of the image, and keeps a collection of areas seen in good parts. For a new part, it asks of every area: *have I seen something like this before?* If even the closest match is far away, the area is suspicious.

## How many parts are stopped

![Defects caught and false alarms, both methods](figures/comparison_results.png)

PatchCore wins clearly on every product: the plausible ranges for defects caught (black lines) do not overlap. False alarms look the same, but with 10 to 13 good parts per product we cannot tell which method is better on them.

| Product | Method | Defects caught | False alarms | Image AUROC | Pixel AUROC |
|---|---|---|---|---|---|
| Bottle | Autoencoder | 23 of 31 | 0 of 10 | 0.92 | 0.90 |
| | **PatchCore** | **31 of 31** | 1 of 10 | 1.00 | 0.98 |
| Pill | Autoencoder | 16 of 68 | 0 of 13 | 0.70 | 0.91 |
| | **PatchCore** | **60 of 68** | 0 of 13 | 0.94 | 0.98 |
| Capsule | Autoencoder | 17 of 53 | 1 of 11 | 0.71 | 0.97 |
| | **PatchCore** | **50 of 53** | 0 of 11 | 0.99 | 0.98 |
| Average | Autoencoder | | | 0.78 | 0.93 |
| | **PatchCore** | | | 0.98 | 0.98 |

*Image AUROC: does it rank defective parts above good ones? Pixel AUROC: does it point at the right spot? 1 is perfect, 0.5 is guessing.*

## The same parts, side by side

![Five parts seen by both methods](figures/comparison_examples.png)

*Each example is the middle case of its group, chosen by the program, not by hand.*

| Verdict on the 152 defective parts | Parts |
|---|---|
| Both catch it | 53 |
| Only PatchCore catches it | 88 |
| Only the autoencoder catches it | 3 |
| Both miss it | 8 |

## Which defects are caught

![Defects caught by type, both methods](figures/comparison_by_defect.png)

The biggest gains are where the simple method was almost blind: printing errors (2 of 20 before, 20 of 20 now), scratches (1 of 23, now 19 of 23) and stains on bottles (3 of 10, now 10 of 10).

## Why the simple method misses so many

The autoencoder squeezes a photo into few numbers and draws it again. Having seen only good parts, it should draw a good part, so the difference shows the defect. In practice:

- **It notices strong colour changes, not strange things.** Broken glass shines, so it is caught. A large brown stain on dark glass changes the colours only a little, so it is missed.
- **It confuses normal details with defects.** Good pills have red specks in random places, and the model blurs them. Those errors are as large as the ones caused by many real defects, so the alarm level has to be set high.

![Pills seen by the autoencoder](figures/autoencoder_pill_heatmaps.png)

## What PatchCore still misses

- **11 defects:** 4 cracks, 3 colour spots and 1 scratch on pills, and 3 scratches on capsules.
- **They are near misses:** each scored between 90% and 99% of the alarm level.
- **On pills, size matters:** all 8 missed defects are in the smaller half. The larger half was caught completely (34 of 34).
- **Three pill defects were caught only by the autoencoder:** two tiny colour spots and a chipped edge.
- **Not every alarm points at the defect:** 127 of 141 did. In the other 14 the part was rightly stopped, but the most suspicious point was somewhere else.

## How many good areas must it remember?

PatchCore keeps only 1% of the good areas, chosen to be as different from each other as possible. We checked this choice against two others. The 1% options were repeated three times, to see how much the result moves by chance.

![Defects caught with three memory sizes](figures/coreset_test.png)

| What it remembers | Defects caught, of 152 | False alarms, of 34 | Time per photo | Memory |
|---|---|---|---|---|
| **1%, chosen with care** | **137 to 141** | 0 to 1 | 22 ms | 9 MB |
| 1%, chosen at random | 97 to 100 | 1 to 2 | 21 ms | 9 MB |
| 10%, chosen with care (one run) | 136 | 0 | 44 ms | 95 MB |

- **Choosing with care matters.** With a random choice, capsules collapse from about 50 defects caught of 53 to fewer than 20. A likely reason: rare but normal details, such as the printed name, are left out and look suspicious on good parts, so the alarm level rises.
- **Remembering more does not help.** Ten times more areas take twice the time per photo and catch no more defects.
- **Our main result is the luckiest of the three runs.** The other two caught 137 and 138. The gap with the autoencoder (56) stays very large.

## Cost

| | Autoencoder | PatchCore |
|---|---|---|
| Preparation, per product | 3 to 6 minutes of training | 12 to 17 seconds, no training |
| Time per photo (Mac M2) | 6 to 9 ms | 19 to 21 ms |
| Kept after preparation | a small network (4 MB) | a collection of good areas (about 10 MB) and a pretrained network (138 MB) |

## Limits

- The autoencoder was not tuned, so a better one could narrow the gap.
- PatchCore moves by a few defects from one run to another (137 to 141 of 152). The 10% option was run only once.
- The good validation parts also helped set the alarm level, so the false alarms are slightly optimistic.
- The photos come from a clean benchmark with a fixed camera and good lighting. A real line is harder.

---

Numbers: [validation_results.csv](validation_results.csv), [validation_predictions.csv](validation_predictions.csv) and [coreset_test.csv](coreset_test.csv). To reproduce: `make autoencoder patchcore coreset charts`.

Images from MVTec AD, Bergmann et al., CC BY-NC-SA 4.0, https://www.mvtec.com/company/research/datasets/mvtec-ad. The figures that contain them are shared under the same licence.

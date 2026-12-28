# Final test: does it work on parts it has never seen?

**In short:** PatchCore caught 153 of 161 defective parts (95%). It also stopped 5 good parts of 35 (14%), about three times more than the 5% we aimed for. It finds defects well; the alarm level needs more good parts to be set properly.

Models and alarm levels were fixed before this test. The test was run once, and nothing was changed afterwards.

## Results

![Defects caught and false alarms in the final test](figures/final_results.png)

| Product | Method | Defects caught | False alarms | Image AUROC | Pixel AUROC |
|---|---|---|---|---|---|
| Bottle | Autoencoder | 26 of 32 | 0 of 10 | 0.96 | 0.88 |
| | **PatchCore** | **32 of 32** | 1 of 10 | 1.00 | 0.99 |
| Pill | Autoencoder | 28 of 73 | 1 of 13 | 0.75 | 0.94 |
| | **PatchCore** | **69 of 73** | 2 of 13 | 0.96 | 0.98 |
| Capsule | Autoencoder | 19 of 56 | 1 of 12 | 0.75 | 0.96 |
| | **PatchCore** | **52 of 56** | 2 of 12 | 0.98 | 0.99 |
| **All** | Autoencoder | 73 of 161 (45%) | 2 of 35 (6%) | | |
| | **PatchCore** | **153 of 161 (95%)** | **5 of 35 (14%)** | | |

*AUROC: 1 is perfect, 0.5 is guessing.*

- **Defects caught:** the plausible range for PatchCore is 90% to 98%. On validation it was 93%, so the result held on new parts.
- **False alarms:** the plausible range is 6 to 29 per 100 good parts. The simple method had fewer (2 against 5), but with 35 good parts this difference may be chance.
- **Part by part:** 83 defects were caught only by PatchCore, 3 only by the autoencoder, 70 by both and 5 by neither.

## Which defects are caught

![Defects caught by type in the final test](figures/final_by_defect.png)

## How close were the mistakes?

![Scores of good and defective parts](figures/final_scores.png)

Every mistake is near the alarm level: missed defects scored 90% to 100% of it, and good parts stopped by mistake 102% to 107%. Moving the level would only trade one kind of mistake for the other.

## The 8 missed defects

![All the missed defects](figures/final_missed.png)

- **Chipped pill edges (3):** the chip is as dark as the background, so it may look like a normal edge.
- **Faint scratches (3)**, a small printing error and a tiny crack that covers 0.04% of the photo.

## The 5 good parts stopped by mistake

![All the false alarms](figures/final_false_alarms.png)

- **Pills (2):** unusual groups of red specks, which are normal on this product.
- **Capsules (2):** a reflection near the printed name, and a mark on the background, outside the capsule.
- **Bottle (1):** a slightly different reflection on the ring.

## Why more false alarms than planned?

The alarm level was meant to let 95% of good parts pass. If that were the true rate, 5 or more alarms in 35 parts would happen only about 3 times in 100, so the true rate is probably higher. The likely reason is that the level was set with only 41 to 53 good parts per product, and a few parts more or less move it. The good parts themselves look similar in the two groups: their typical scores are almost the same.

## What this means on a production line

- **Good use today:** a first filter. It points a person to the suspicious parts and shows where to look.
- **Not ready to reject parts alone:** about 1 good part in 7 would be stopped.
- **First improvements to try:** set the alarm level with a few hundred good parts, ignore the background around the part, and look more closely at the edges. Each needs new images to be tested fairly, because this final test is now used.

## Limits

- Few good parts (35), so the false alarm rate is a rough estimate.
- When a defective part was stopped, the most suspicious point was on the defect in 144 cases of 153.
- One run of PatchCore. On validation, other runs changed the result by a few defects.
- A clean benchmark: fixed camera, aligned parts, good lighting. A real line is harder.

---

Numbers: [final_results.csv](final_results.csv) and [final_predictions.csv](final_predictions.csv). How the choices were made: [patchcore_vs_autoencoder.md](patchcore_vs_autoencoder.md).

Images from MVTec AD, Bergmann et al., CC BY-NC-SA 4.0, https://www.mvtec.com/company/research/datasets/mvtec-ad. The figures that contain them are shared under the same licence.

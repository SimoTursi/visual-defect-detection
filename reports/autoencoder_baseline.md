# The simple method: what the autoencoder catches and misses

**In short:** the simple method caught 56 of 152 defective parts (37%) and wrongly stopped 1 good part of 34. It is useful as a starting point, but not good enough for a production line.

These are validation results, used to make choices. The final test is still untouched.

## How it works

The model studies photos of good parts only. It squeezes each photo into few numbers and draws it again from memory. Faced with a defect it has never seen, it should draw a good part instead, so the difference between the two photos shows the problem.

## How many parts are stopped

![Defects caught and false alarms per category](figures/autoencoder_results.png)

The alarm is set so that at least 95% of good parts pass. At that level the method works fairly well on bottles, but lets most defective pills and capsules through. False alarms are low, but with 10 to 13 good parts per category that number is only a rough guide.

| Category | Defects caught | False alarms | Ranks parts correctly (image AUROC) | Finds the right spot (pixel AUROC) |
|---|---|---|---|---|
| Bottle | 23 of 31 | 0 of 10 | 0.92 | 0.90 |
| Pill | 16 of 68 | 0 of 13 | 0.70 | 0.91 |
| Capsule | 17 of 53 | 1 of 11 | 0.71 | 0.97 |
| Average | | | 0.78 | 0.93 |

*AUROC: 1 is perfect, 0.5 is guessing.*

## Which defects are caught

![Defects caught by type](figures/autoencoder_by_defect.png)

Broken glass is easy: it shines, so the colours change a lot. Scratches and printing errors are almost always missed.

## Why defects are missed

**It notices strong colour changes, not strange things.** The brown stain in the last row below is large and obvious to a person. The model draws a greyish stain in its place, the colours stay close, and no alarm rings.

![Bottle examples](figures/autoencoder_bottle_heatmaps.png)

**It confuses normal details with defects.** Good pills have red specks in random places, and the model blurs them. Those small errors are as large as the ones caused by many real defects, so the alarm level has to be set high.

![Pill examples](figures/autoencoder_pill_heatmaps.png)

The one false alarm on capsules has a similar cause: a brand name printed on a good capsule, which the model could not redraw.

![Capsule examples](figures/autoencoder_capsule_heatmaps.png)

*Each row is the middle case of its group, chosen by the program, not by hand.*

**It often looks in the right place, but too weakly.** Of the 56 alarms on defective parts, 49 pointed at the real defect.

**Small size is only part of the story.** On capsules, it caught 5 of the 27 smaller defects and 12 of the 26 larger ones. On pills, size made no difference: 8 of 34 in both halves.

## Limits

- One configuration was tried, with no tuning. A tuned autoencoder could do better.
- The good validation parts also helped set the alarm level, so the false alarms shown here are slightly optimistic.
- The photos come from a clean benchmark with a fixed camera and good lighting. A real line is harder.

## What comes next

PatchCore will be judged on the same parts with the same rules. It compares how each area looks with a collection of good areas, instead of comparing colours pixel by pixel. To be worth its extra complexity, it must clearly beat these numbers.

---

Numbers: [validation_results.csv](validation_results.csv) and [validation_predictions.csv](validation_predictions.csv). To reproduce: `make autoencoder charts`.

Images from MVTec AD, Bergmann et al., CC BY-NC-SA 4.0, https://www.mvtec.com/company/research/datasets/mvtec-ad. The figures that contain them are shared under the same licence.

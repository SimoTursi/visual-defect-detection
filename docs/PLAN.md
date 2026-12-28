# Plan: visual defect detection on MVTec AD

Time budget: about 10 to 15 hours per week. Steps 1 to 7 are the core project. Step 8 is optional and starts only after step 7 works and has been reviewed.

## Documents
- `docs/`: short notes only (a few lines each): `data.md`, `models.md`, `validation.md`, `results.md`, written as each step finishes.
- `reports/`: result tables, heatmaps, error analysis, one-page summary.
- `README.md`: the final summary of the whole project, written at step 7 from real results.

## Images
Images are central, for readers who do not know ML: idea-in-one-picture, photo/mask/heatmap side by side (hits and misses), score distributions with threshold, autoencoder vs PatchCore, one clear results chart, a README hero image or GIF. Each step produces its figures in `reports/figures/`. `notebooks/` only if needed.

## Business question
A quality engineer on a production line (for example tablets, capsules or bottles) wants a system that learns from images of good parts only, because defects are rare and come in unpredictable forms. It must say "this part is suspicious" and show where. How many real defects does it catch, and how many good parts does it wrongly stop? How much better is PatchCore than a simple autoencoder?

## Data
MVTec AD: 15 categories of objects and textures, with `train/good`, `test/good`, `test/<defect type>` and pixel masks in `ground_truth/`. Licence confirmed on the official MVTec page as CC BY-NC-SA 4.0 (non-commercial): re-check in step 1. The dataset never goes in the repo; a few credited figures are allowed in README and reports. Categories, confirmed at the end of step 1: `bottle`, `pill`, `capsule` (`hazelnut` or `screw` only as an optional extra in step 8).

## Metrics
Image-level AUROC and pixel-level AUROC per category and averaged, for the autoencoder and PatchCore. Plain-language metric: at a threshold where 95% of good validation parts pass, % of defects caught and false alarms per 100 good parts. Inference time per image on the Mac.

## Split rule (no leakage)
Train on `train/good` only, minus a fixed random 15% that the models never see: together with the good validation images, it is used to choose the alert threshold (decided at the end of step 1, because `test/` has only 20 to 26 good images per category). Split `test/` once into validation and final test (stratified by defect type, fixed seed, saved to `data/processed/split.csv`). Thresholds and hyperparameters on validation; final test used once at the end.

## Steps (one deliverable each)
1. **Setup and decisions.** Repo, `.gitignore`, pinned `requirements.txt`, Makefile, provisional README. Check licence and download. Check whether `mps` works (the Mac has 8 GB RAM, already confirmed). Confirm the categories. Deliverable: repo skeleton and a short data note.
2. **Data loading and the split.** `src/data.py` dataset class (image, label, mask), the one-time validation/test split, duplicate check, tests. Deliverable: split file, tests passing, a notebook showing good and defective examples with masks.
3. **Scoring and evaluation tools.** Functions for image score, anomaly map, AUROC (image and pixel), the plain-language metric, and a heatmap plot, tested on a toy example. Deliverable: `src/metrics.py`, `src/viz.py`, tests.
4. **Baseline: autoencoder.** Small convolutional autoencoder trained on good images of one category (then the others), reconstruction error as score and map. Deliverable: baseline table on validation, heatmap examples, honest notes on why it blurs or misses small defects.
5. **PatchCore.** Frozen pretrained ResNet, features from two layers, memory bank with subsampling, nearest-neighbour score and anomaly map upsampled to image size. First on one category, then all chosen ones. Deliverable: comparison table PatchCore vs autoencoder on validation, memory and speed notes, a clear choice with reasons. If PatchCore does not win somewhere, say so.
6. **Final test and error analysis.** Pick the threshold on validation, run the final test once. Which defect types and sizes are missed, which good parts raise false alarms, with heatmap examples. Deliverable: error report and the plain-language metric on the test part.
7. **Streamlit app and write-up.** Upload a photo, choose the category, see score, verdict and highlighted defect. README in English, one-page summary for non-technical readers, CV lines, LinkedIn post. Deliverable: working app and README.
8. **Optional extras (after step 7).** Examples: a few more categories, a comparison with Anomalib as cross-check, a lighter backbone for speed, or a small test on images with changed lighting to show the limits. Decide what is worth the time.

## Main risks
- Licence: non-commercial only; the dataset never in the repo, only a few credited figures (same licence), checked in step 1.
- No validation set in MVTec AD: solved with the one-time split, but with few defective images per category the validation numbers are noisy. State it.
- PatchCore memory on a Mac with 8 GB RAM: subsampling and chunked search; the reduction can lower the score a little, so measure it.
- `mps` gaps or slowness: fall back to CPU, keep image size at 224.
- Benchmark is cleaner than reality: say it in the README and limits.
- Autoencoder may reconstruct defects too well and score badly: that is a finding, not a failure.

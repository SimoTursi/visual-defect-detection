# Results

Final test, run once on images never used before, with models and thresholds already fixed.

| | Autoencoder | PatchCore |
|---|---|---|
| Defects caught | 73 of 161 (45%) | **153 of 161 (95%)** |
| Good parts stopped by mistake | 2 of 35 (6%) | 5 of 35 (14%) |
| Mean image AUROC | 0.82 | **0.98** |
| Mean pixel AUROC | 0.92 | **0.98** |

- PatchCore clearly catches more defects on all three products.
- Its false alarms are above the 5% target. The rate is uncertain (6 to 29 per 100), because good test parts are few.
- Most missed defects are chipped pill edges and faint scratches, all just below the alarm level.

Details: [final report](../reports/final_report.md) and [comparison on validation](../reports/patchcore_vs_autoencoder.md).

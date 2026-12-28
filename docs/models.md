# Models

Both models learn from good parts only and give each part a heatmap and a score: its most suspicious point.

- **Autoencoder (baseline):** squeezes a 224x224 photo into 3,136 numbers and rebuilds it. The score is the rebuilding error. Trained from scratch for 100 rounds per category, about 3 to 6 minutes each on a Mac M2. Results: [report](../reports/autoencoder_baseline.md).
- **PatchCore:** added in step 5.

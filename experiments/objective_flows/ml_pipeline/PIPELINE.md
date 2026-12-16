# Idea 1: different objectives, different flows

Design: https://claude.ai/artifact/4ufFriHy2SASWYvtG4jWT3
marimo is not installed in the project environment, so steps are plain scripts with saved figures.

| # | Step | Status | Result |
|---|------|--------|--------|
| 1 | Data inspection | done | CIFAR-10: 60,000 images, balanced, no duplicates, none shared by train and official test |
| 2 | EDA | done | untrained ResNet-18 layer Ricci coefficient -0.55 (channel means); matched random noise alone gives -0.58 |
| 3 | Problem definition | done | contract in the design doc, waiting for Kaustav |
| 4-8 | Cleaning, engineering, split, features, preprocessing | todo | |
| 9-12 | Baseline, training, tuning, evaluation | todo | |
| 13-16 | Error analysis, final test, deployment (not needed), wrap-up | todo | |

## Gates
- Gate A: pending
- Gate B: pending

## Contract
- Question: does each training loss leave its own layerwise flow, beyond what matched random noise gives?
- Unit: one trained network (setting x seed). Seeds: 100 for tuning, 0/1/2 final.
- Primary measure: layer Ricci coefficient (approx-Ollivier, k = 2.5% of 2,000 points) minus the jitter null of the same layer.
- Validation: first 10% of default_rng(0).permutation(50,000), as in the other project studies. Official test used once.

## Figures
- Figure 01_missingness.png: No column has missing values.
- Figure 02_target_balance.png: label=frog is 10.0% of 60,000 rows, so a majority-class dummy scores 10.0%; the minority share is 10.0%.
- Figure 02_distributions.png: Histograms of 3 numeric features; 1 are strongly skewed (colourfulness), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with label: pixel_mean (0.19); anything above 0.95 is a leakage suspect.
- Figure 01_images.png: Two raw training images per class: small 32x32 colour photos, ten balanced classes.
- Figure 02_untrained_flow.png: Layer Ricci coefficient with no training at all, next to chance-level controls (k=25, 3 networks). Any flow a loss creates must be read relative to these lines, not relative to zero.

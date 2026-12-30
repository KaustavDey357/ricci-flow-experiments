# Idea 1: different objectives, different flows

Design: https://claude.ai/artifact/4ufFriHy2SASWYvtG4jWT3
marimo is not installed in the project environment, so steps are plain scripts with saved figures.

| # | Step | Status | Result |
|---|------|--------|--------|
| 1 | Data inspection | done | CIFAR-10: 60,000 images, balanced, no duplicates, none shared by train and official test |
| 2 | EDA | done | untrained ResNet-18 layer Ricci coefficient -0.55 (channel means); matched random noise alone gives -0.58 |
| 3 | Problem definition | done | contract in the design doc, approved by Kaustav 2026-12-17 |
| 4-8 | Cleaning, engineering, split, features, preprocessing | done | no cleaning needed; 45,000 training and 5,000 validation images, none shared; fixed channel constants for scaling; two random views per image for every loss |
| 9-12 | Baseline, training, tuning, evaluation | done | 33 of 33 networks, no failures. Validation main score: untrained +0.06, cross-entropy -0.16, autoencoder -0.15, regression -0.09, SimCLR -0.04, VICReg -0.01, random labels +0.16, random pairs +0.15. Cross-entropy prediction supported; SimCLR and autoencoder predictions not supported; regression partly; collapse link supported for cross-entropy |
| 13-16 | Error analysis, final test, deployment (not needed), wrap-up | todo | |

## Gates
Kaustav approved the design, data split, settings trials on seed 100 and the 30 final runs in one message on 2026-12-17 ("approved").
- Gate A: approved 2026-12-17
- Gate B: approved 2026-12-17
- Gate C: pending, asked 2026-12-20

Model rationale:
- traits: multiclass images, 60,000 rows, ten balanced classes, no dates, no groups
- baseline: untrained ResNet-18 (seeds 0/1/2), plus random-label and random-pair controls
- candidates: ResNet-18 trained with cross-entropy, SimCLR, VICReg, autoencoder, regression, and three cross-entropy/SimCLR mixes
- ruled out: pretrained backbones (the question is what each loss does from scratch); tree models (no layers to measure)
- metric: excess flow measure per layer (quantity under study); linear-probe accuracy and each loss's own validation loss as evidence of learning

Choices fixed on 2026-12-17 before any training:
- Main score of a network: mean `unique_excess` over the 8 steps stem -> block 8, channel means, k=50, 2,000 validation probe images. The input -> stem step is reported but left out, because pixels are not channel means.
- Learning rate per loss chosen on seed 100 from 0.03, 0.1, 0.3 with 15-epoch runs, by that loss's own validation objective (cross-entropy, regression, autoencoder) or linear-probe validation accuracy (SimCLR, VICReg); never by a flow measure. Random labels use the cross-entropy rate, random pairs and mixes the SimCLR rate.
- Same for all: SGD with momentum 0.9, weight decay 5e-4, batch 512 images x 2 views, 50 epochs, 5 warm-up epochs then cosine, gradient clipping at 5.
- Supported = all 3 seeds agree in direction and the gap exceeds the spread between untrained networks.

## Running
- GPU: wrap each single training run in WSL as `flock ~/.ricciflow_gpu.lock <command>`, one run per lock hold, so the parallel studies alternate. Start only after first_round.py has ended. 2 CPU threads.

- Start or resume: start.ps1 (runs run_all.sh outside the Claude app, because an app update on 2026-12-18 was followed by WSL stopping). Stop cleanly: stop.sh (stops only Idea 1). Kaustav confirmed on 2026-12-19 that the manual kill of 2026-12-18 was not intended and asked to resume.

## Contract
- Question: does each training loss leave its own layerwise flow, beyond what matched random noise gives?
- Unit: one trained network (setting x seed). Seeds: 100 for tuning, 0/1/2 final.
- Primary measure: `unique` in flow_metrics.step_test (share of the link-length change that only curvature explains, with current length and smoothing at 0.05 and 0.3 removed; semi-partial), minus the matched-noise value of the same layer; k = 2.5% of 2,000 points. Checks: 02b_power_check.py, 02c_smoothing_check.py. The paper's hop-distance coefficient and plain link length are secondary.
- Validation: first 10% of default_rng(0).permutation(50,000), as in the other project studies. Official test used once.

## Figures
- Figure 01_missingness.png: No column has missing values.
- Figure 02_target_balance.png: label=frog is 10.0% of 60,000 rows, so a majority-class dummy scores 10.0%; the minority share is 10.0%.
- Figure 02_distributions.png: Histograms of 3 numeric features; 1 are strongly skewed (colourfulness), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with label: pixel_mean (0.19); anything above 0.95 is a leakage suspect.
- Figure 01_images.png: Two raw training images per class: small 32x32 colour photos, ten balanced classes.
- Figure 02_untrained_flow.png: Layer Ricci coefficient with no training at all, next to chance-level controls (k=25, 3 networks). Any flow a loss creates must be read relative to these lines, not relative to zero.
- Figure 02_power_check.png: Each dot is one step on untrained features; black bars are means. A useful measure must be clearly negative for the planted curvature flow, positive for the reversed one and near zero for noise.
- Figure 04_split_sizes.png: Images per class after the shared 90/10 split: every class keeps about 4,500 training and 500 validation images, and no image is in both parts.
- Figure 08_views.png: Original images and the two random views every loss is trained on: crop, flip, colour change and occasional greyscale. All losses get the same kind of views.
- Figure 12_flow_scores.png: Main score of every network against the untrained range; the trained losses fall on the Ricci-like side, broken-signal controls on the other.
- Figure 12_flow_by_block.png: Where in the network the flow happens: last block for classification and regression, blocks 5 to 8 for the autoencoder.

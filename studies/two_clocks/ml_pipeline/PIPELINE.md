# Idea 5: depth and training time as two clocks

Scope: this folder only. Design approved by Kaustav 17 Dec 2026.

## Steps
| # | Step | Status | Result |
|---|------|--------|--------|
| 1 | Data inspection | done | CIFAR-10: 50,000 + 10,000 images, no exact duplicates within or across files |
| 2 | EDA | done | classes exactly balanced; noise alone gives a Ricci coefficient of -0.1 to -0.6; measurement check on known changes below |
| 3 | Problem definition | done | contract below, approved 2026-12-17 |
| 4-8 | Cleaning, split, features, preprocessing | done | 45,000 train / 5,000 validation; 1,000 probe images (100 per class) from validation |
| 9-12 | Baselines, training, tuning, evaluation | done | 33 of 33 runs, 24 measured; answers in ../RESULTS.md (validation images only) |
| 13-16 | Error analysis, final test, wrap-up | closed | official test images not scored, by Kaustav's decision on 2026-12-18; validation accuracies are the reported ones; no deployment |

## Approvals
Kaustav approved the design, the data split, tuning and the 33 training runs on 2026-12-17 (thread message "Yes I approve."). Official test images need a separate approval.
- Gate A: approved 2026-12-17
- Gate B: approved 2026-12-17

## Contract (step 3)
**Questions**
1. Training time as a flow: from one checkpoint to the next, do high-curvature links at the last layer shorten?
2. Swapping clocks: does layer l of the trained network resemble the last layer at an earlier checkpoint, with deeper layers matching later checkpoints?
3. Learning rate: does a larger rate move that match to earlier steps?
4. Only if 2 holds: does early geometry forecast final accuracy better than early validation accuracy does?

**Networks (CIFAR-10, 10 classes, seeds 0, 1, 2)**
- ResNet-20; the same network without shortcuts; small ViT (patch 4, width 128, 8 blocks).
- Main: 3 networks x 3 seeds = 9 runs.
- Random labels: ResNet-20 and ViT x 3 seeds = 6 runs.
- Learning rate, ResNet-20: one third, three times, and constant instead of cosine, x 3 seeds = 9 runs.
- Tuning: 3 learning rates per network on seed 100, chosen by validation accuracy = 9 runs. Total 33.
- 50 checkpoints on a log scale, including the untrained network. Weights are saved, so every measurement can be redone. An interrupted run resumes.

**Measurements on the 1,000 probe images**
- Link-length coefficient (flow_test.edge_test): over kNN links, correlation of curvature with log length change, current length partialled out, minus noise that keeps the same share of neighbours. k=50, checked at k=15. This is the primary measure.
- The paper's hop-distance coefficient, also minus matched noise, for comparison with the paper.
- Both measured forwards and backwards in time. A flow has a direction; noise does not.
- Depth-time map: bias-corrected CKA and distance between curvature distributions, for every (layer, checkpoint) pair.

**Controls for the map**
- shuffled checkpoints;
- no-shortcut network, because shortcuts copy features;
- layers of one seed against checkpoints of another, which removes the shared starting weights;
- class averages removed, to see whether the match is only shared progress in separating classes;
- random labels.

**Decision rules, fixed before training**
- Q1 yes: noise-corrected link-length coefficient below 0 on all 3 seeds with a 95% interval below 0, in at least 2 of 3 networks. "Ricci-specific" needs more, see the amendment.
- Q2 yes: deeper layers match later checkpoints (rank correlation at least 0.8) on all 3 seeds, in both ResNet-20 and the no-shortcut network, also across seeds, with at least half of the layers matching a checkpoint that is neither the first nor the last.
- Q3 yes: the best-match step falls as the learning rate rises, same direction on all 3 seeds.
- Q4 is exploratory: too few runs for a firm claim.
- Otherwise the answer is reported as no or unclear. Rules are not changed afterwards.

**Amendment, 2026-12-17, before any training run**
- The approved design separated Ricci flow from smoothing by adding link density and same-class membership. On known changes (check_specific.py, 3 networks x 3 seeds) that test failed: plain smoothing still scored -0.73 to -0.80.
- Replacement (flow_test.beyond_test, idea from the Idea 1 study): also remove the length change that one plain-smoothing step would cause, plus same-class membership, then subtract matched noise.
- On known changes it gives -0.40 to -0.66 for a curvature-driven step, +0.45 to +0.74 for the reverse, -0.05 to +0.04 for class contraction, 0 for mild smoothing, but -0.11 to -0.28 for strong smoothing.
- Rule: "Ricci-specific" needs a value below -0.30 on all 3 seeds with a 95% interval below 0, in at least 2 of 3 networks. Values between -0.30 and 0 are reported as "cannot be told from smoothing". A mix of strong smoothing and curvature can be missed (+0.28 to -0.37), so a value above -0.30 does not rule out a weak curvature part.

## Planned rules for steps 4-8
- Cleaning: none needed. Pixels divided by 255, standardised per channel with training-set values only. Random crop and flip for training; none for probe images.
- Validation = first 5,000 of default_rng(0).permutation(50,000). Official test images are scored once, at the end.
- SGD with momentum and cosine schedule for the ResNets, AdamW for the ViT, batch 128, 30 epochs planned.

Model rationale:
- traits: 10 balanced classes, 60,000 images, no dates, no groups
- baseline: chance (10%), the untrained network, and random-label training
- candidates: ResNet-20, the same network without shortcuts, small ViT
- ruled out: ResNet-18 at full width (the GPU is shared by about 8 studies); pretrained models (training checkpoints are needed)
- metric: noise-corrected link-length coefficient and the depth-time match; accuracy only confirms that networks learned

## Measurement check (untrained networks, 3 seeds)
Known artificial changes, coefficient minus matched noise, step size 1.0 (ResNet-20 / ViT):
| Change | Paper's coefficient | Link-length coefficient |
|---|---|---|
| Curvature-driven contraction | +0.53 / -0.01 | -0.73 / -0.55 |
| The reverse | +0.77 / +0.57 | +0.73 / +0.51 |
| Same step, curvature shuffled | +0.11 / -0.02 | -0.11 / +0.07 |
| Plain smoothing, no curvature | -0.06 / -0.29 | -0.83 / -0.82 |

## Cost
Measured: about 11 s per pair of point clouds for both coefficients in both directions, on 2 CPU threads. Training speed is not measured yet.

## Figures
- Figure 01_missingness.png: No column has missing values.
- Figure 02_target_balance.png: label=6 is 10.0% of 60,000 rows, so a majority-class dummy scores 10.0%; the minority share is 10.0%.
- Figure 02_distributions.png: Histograms of 4 numeric features; 0 are strongly skewed (none), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with label: pixel_std (0.13); anything above 0.95 is a leakage suspect.
- Figure 01_samples.png: One raw training image per class. These are the ten classes every network will learn.
- Figure 02_noise_null.png: Ricci coefficient when untrained features are only jittered with random noise. Any value here arises with no flow at all, so a real training step has to be more negative than noise that keeps the same share of neighbours.
- Figure 02_power_check.png: Known artificial changes applied to untrained features. The paper's coefficient does not turn negative for a real curvature-driven step; the link-length version does, and flips sign for the reverse. Plain smoothing also gives a negative value, so a negative result shows smoothing, not Ricci flow specifically.
- Figure 04_split_sizes.png: Images per class after the split. Each class keeps about 4,500 training images, and the 1,000 probe images are balanced and never trained on.
- Figure 12_two_clocks.png: For each layer of the trained network, the training step whose last layer resembles it most (CKA). In the ViT deeper layers match steadily later steps. In the convolutional networks most layers share one early step, then the last two or three jump to late steps.
- Figure 12_flow_over_training.png: Each dot is one seed. The measure sees a curvature flow planted into trained features, and its reverse, but real training steps sit near zero, so training time does not behave like Ricci flow at the last layer.

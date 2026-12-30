# Idea 8, Option A: does a Ricci-flow-matching regularizer help training?

| step | status | result |
|---|---|---|
| 1 Data inspection | done | CIFAR-10: 50,000 + 10,000 images, no exact repeats, no image in both files |
| 2 EDA | done | 3 figures, explained at the bottom |
| 3 Problem definition | done | contract below |
| 4-8 Preparation | done | 45,000 train / 5,000 validation, class-balanced; label noise and 10% subset made from the training part only |
| 9-12 Baselines, training, tuning, evaluation | stage 1 and follow-up done 2026-12-19 | curvature adds something with 40% wrong labels, but standard regularizers do better; no help with 10% of the data |
| 13-14 Error analysis, official test images | todo | |
| 15-16 | not applicable | research experiment, nothing is deployed |

- Gate A: approved 2026-12-17
- Gate B: approved 2026-12-17

Both come from Kaustav's "Yes" of 2026-12-17 (02:24 IST), which answered whether they approve the problem setup and data preparation and stage 1 (54 training runs) on the laptop GPU once the multiclass/Transformer run finishes. Stage 2 is not approved.

- Notebooks: marimo is not in the project environment, so the steps are plain scripts with saved figures.

Model rationale:
- traits: images, 45,000 training images (4,500 in the small-data setting), 10 balanced classes, no dates, no groups
- baseline: cross-entropy alone (guessing scores 10%)
- candidates: CIFAR ResNet-18 with cross-entropy plus the flow loss or one of its controls
- ruled out: pretrained networks (the question is what the regularizer does during training); larger networks (one shared laptop GPU)
- metric: accuracy on correctly labelled images; calibration error and accuracy under PGD attack beside it

## Contract
- Question: does pushing layers toward a discrete Ricci flow step improve training, and is the curvature the reason?
- Loss (flow_reg.py): for each kNN link at block l, target length at block l+1 = old length x (1 - step x curvature), both divided by their mean. Squared gap. No gradient through graph, curvature or target. No labels used, so wrong labels cannot enter it.
- Where: residual blocks 5 to 8 (3 transitions), features average-pooled to 2x2; every 4th step; k = 10 in batches of 256; step 0.5; approximate Ollivier curvature.
- Same for every arm: crop and flip, SGD with momentum, cosine schedule, weight decay 5e-4, same number of updates, same images, same wrong labels and same starting weights within a seed. Last-epoch weights, no early stopping.
- Flow gradient is capped at the size of the cross-entropy gradient, because an earlier uncapped version drowned the task.

## Controls (each gets its own strength, tuned with the same budget)
1. anti: flipped sign
2. random: the same curvature values shuffled over the links
3. keep: curvature 0, every link keeps its relative length. Not in the original document; it separates curvature from simply tying neighbouring layers together.

## Stage 1: is it the curvature?
- Settings: CIFAR-10 with 40% wrong labels; CIFAR-10 with 10% of the data. These are where the document expects the largest gains.
- Arms: cross-entropy, ricci, anti, random, keep. Seeds 0, 1, 2 = 30 final runs.
- Tuning: 3 strengths per regularized arm and setting on seed 100 = 24 runs, chosen on the 5,000 validation images (correct labels).
- Updates: 7,040 (40 epochs) with full data, 3,000 with the 10% subset.
- Cost: about 11 and 5 minutes per run from the measured step time, so about 7 GPU hours without competition.
- Go rule: ricci beats cross-entropy and all three controls on all 3 seeds in at least one setting. Otherwise the claim fails and the larger grid is not run unless Kaustav wants it.
- Final weights are saved, so later measurements need no retraining.

## Stage 2: is it useful? (only after a go, and a new question to Kaustav)
- CIFAR-10 and CIFAR-100, each with 0%, 20%, 40% wrong labels and with 10% of the data; CIFAR-10-C for distribution shift. CIFAR-100 and CIFAR-10-C must be downloaded.
- Extra baselines: stronger weight decay, label smoothing, mixup, and a curvature regularizer in the style of CurvSSL (cosine-based curvature score per image, matched across two augmentations).
- Ablations: which layers, step size.
- Estimate: 216 final runs, about 35 GPU hours plus tuning.

## Reading the flow measurements
- A negative Ricci coefficient or stretch-curvature correlation is not evidence of a learned flow: the Idea 1 study reports about -0.58 on CIFAR-10 for random noise added to the same points with no network, and -0.55 for an untrained ResNet-18 (k = 25).
- So every flow value is reported minus a matched-noise null (jitter_null from the Idea 1 study) and next to the untrained network. The go rule uses accuracy only and is unchanged.
- The GPU is shared in turn with the other studies after first_round.py ends.

- Preferred measure if a flow value is reported: link-length change against curvature with current length and one plain-smoothing step partialled out, then matched noise subtracted (step_test / link_coefs "beyond" in the Idea 1 study's flow_metrics.py). The plain Ricci coefficient can miss a real flow and plain smoothing can imitate one.

## Running it
- launch.ps1 starts or resumes sweep.py (54 runs, one file each, finished ones skipped). Log: results/sweep.log.
- It waits until first_round.py is not running and holds ~/.ricciflow_gpu.lock (WSL) during each single run, so studies that use the same lock take turns.
- Strengths tried: 0.1, 1, 10. If the best is at the edge of this range, that is reported.
- The random target draws a fresh shuffle every time it is used.
- The go rule is judged on the 5,000 held-back images, which also chose the strengths (on a different seed).

## Stage 1 result (validation images, 54 of 54 runs, summarize.py)
| final accuracy, mean of seeds 0-2 | 40% wrong labels | 10% of the data |
|---|---|---|
| cross-entropy | 76.15 | 79.77 |
| ricci | 78.53 | 78.91 |
| anti | 76.09 | 79.55 |
| random | 76.73 | 79.21 |
| keep | 76.60 | 79.59 |

- 40% wrong labels: ricci is ahead on all 3 seeds of cross-entropy (+2.39 +- 0.61), anti (+2.44 +- 1.19), random (+1.80 +- 2.81) and keep (+1.93 +- 2.41). The last two intervals (95%) include zero. Go rule passed.
- 10% of the data: ricci is behind all four on every seed (-0.86 +- 0.60 against cross-entropy).
- The gain is less late overfitting, not a better best point: peak accuracy during training is 81.5 for ricci against 82.0 for cross-entropy, and it fits 23.7% of the wrong labels against 30.3%.
- Calibration error is worse with wrong labels (19.5 against 15.6); attack accuracy differences are within noise.
- Strength: ricci chose 10, the top of the range, while the controls chose 0.1. At strength 10 on the tuning seed the controls fall to 70-73 while ricci reaches 76.9; at strength 1 ricci is at 73.5, below cross-entropy-like levels, so its response to strength is not smooth.
- link_check.py: in cross-entropy networks trained on wrong labels, curvature picks out links between images of the same true class (AUC 0.68, 0.73, 0.83 at blocks 5, 6, 7). Link length does not (0.51, 0.42, 0.40) and explains 4-11% of the curvature. This is a plausible reason the sign matters; it does not prove it.
- Not yet tested: fresh seeds, standard regularizers (label smoothing, mixup, stronger weight decay), strengths above 10, and whether a plain count of shared neighbours does the same as curvature.

## Follow-up check (approved by Kaustav 2026-12-17, 21:49 IST; 37 runs)
- Setting: 40% wrong labels only. New seeds 3, 4, 5 for every arm. Stage 2 is still not approved.
- Tuning on seed 100 (13 runs): ricci 30 in addition to 0.1, 1, 10; shared neighbours 1, 10, 30; label smoothing 0.1, 0.2, 0.4; mixup alpha 0.2, 0.5, 1; weight decay 1e-3, 2e-3, 4e-3. random and keep stay at 0.1 from stage 1.
- Final (24 runs): cross-entropy, ricci, random, keep, shared, label smoothing, mixup, weight decay.
- shared: the curvature is replaced by the number of shared neighbours, rescaled to the curvature's mean and spread.
- Fixed before running: curvature is needed only if ricci beats cross-entropy, random, keep and shared on all 3 new seeds. It is useful only if it also beats the best standard regularizer on average. Measure: final accuracy on the 5,000 held-back images.

## Follow-up result (37 of 37 runs, seeds 3-5, 40% wrong labels, summarize_confirm.py)
| method (strength) | final accuracy | ricci minus it, mean +- 95% CI | wrong labels fitted |
|---|---|---|---|
| mixup (1.0) | 87.22 | -4.63 +- 1.15 | 3.7% |
| weight decay (4e-3) | 85.86 | -3.27 +- 1.03 | 6.1% |
| ricci (30) | 82.59 | | 10.8% |
| shared neighbours (30) | 81.55 | +1.03 +- 0.55 | 11.4% |
| label smoothing (0.4) | 80.29 | +2.30 +- 2.08 | 21.0% |
| cross-entropy | 76.16 | +6.43 +- 1.19 | 30.3% |
| random (0.1) | 75.80 | +6.79 +- 0.51 | 32.2% |
| keep (0.1) | 75.52 | +7.07 +- 0.57 | 31.0% |

- Rule 1, curvature is needed: met. ricci beat cross-entropy, random, keep and shared on all 3 new seeds.
- Rule 2, useful: not met. Mixup and stronger weight decay beat ricci on every seed.
- About five sixths of the gain over cross-entropy is reached by counting shared neighbours, which is itself an ingredient of the curvature formula.
- Against the best accuracy reached during training, ricci (82.8) is close to cross-entropy (82.1) and random (82.7): its benefit is stopping the late drop.
- Limits: the best strengths of ricci, shared, mixup, weight decay and label smoothing were all the highest tried; anti, random and keep were not tried above 10; validation images only; one network and one dataset.

## Combination test (approved by Kaustav 2026-12-19, 19:09 IST; 6 runs)
- Question: does the Ricci target add anything on top of mixup (alpha 1)? 40% wrong labels.
- Tuning on seed 100: flow strength 3, 10, 30. Mixup alone scored 86.94 there. Final: seeds 3, 4, 5 with the same starting weights, batches and mixes as the finished mixup runs. The flow loss sees the mixed images.
- Fixed before running: it adds something only if it beats mixup alone on all 3 seeds.
- Stopped on 2026-12-20 at Kaustav's request after 2 of 6 runs. On tuning seed 100, mixup alone 86.94; with the Ricci target at strength 3: 86.78, at 10: 84.24. Strength 30 and the three final seeds were not run, so the question stays open; the two runs show no sign of a gain.

## Official test images
Scored once, at the end, for the final seeds only. Never used for tuning or for the go rule.

## Checks done without training
- Curvature equals the repo's own code to 1e-7.
- Identical features give loss 0 under keep.
- Optimising free points gives a stretch-curvature correlation of -0.88 (ricci), +0.90 (anti), +0.04 (random), 0.00 (keep), so each target does what its name says.
- Speed on random images, GPU shared with the running sweep: 88 ms per step plain, 93 ms with the flow loss every 4th step, 165 ms every step. 0.8 GB GPU memory.

## Figures
- Figure 01_samples.png: Two raw images from each of the ten classes. Images are tiny (32x32), so some are hard even for people.
- Figure 02_brightness.png: Average brightness per class. Planes and ships are brighter, but the ranges overlap heavily, so brightness alone cannot solve the task.
- Figure 02_target_balance.png: Every class has between 5,000 and 5,000 training images, so plain accuracy is fair and guessing scores 10%.
- Figure 04_splits_and_noise.png: 45,000 images train and 5,000 are held back for tuning. Wrong labels are spread evenly over the other nine classes; validation labels stay correct.
- Figure 12_stage1.png: Dots are seeds, bars are means. With 40% wrong labels the Ricci target ends about 2 points higher on every seed, but its best point during training is no higher: it loses less accuracy late, when the network starts to memorise wrong labels. With 10% of the data it is slightly worse than cross-entropy.
- Figure 12_confirm.png: Dots are the three new seeds, bars are means. All methods train on the same images with 40% wrong labels and are scored on 5,000 correctly labelled held-back images.

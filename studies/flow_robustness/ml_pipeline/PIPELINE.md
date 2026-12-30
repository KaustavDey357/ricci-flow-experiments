# Idea 6: does flow strength predict adversarial robustness?

## Steps
| # | Step | Status | Result |
|---|------|--------|--------|
| 1 | Data inspection | done | CIFAR-10: 50,000 + 10,000 images, 10 balanced classes, no exact duplicates, none shared by the two files. RobustBench CIFAR-10 Linf: 99 models |
| 2 | EDA | done | raw layer Ricci coefficient of untrained PreAct ResNet-18 is -0.485, random noise without a network -0.447 (k=50): the raw value is not evidence of flow |
| 3 | Problem definition | done | contract below, approved by Kaustav 2026-12-17 |
| 4-8 | Cleaning, engineering, split, features, preprocessing | done | no cleaning needed; 45,000 training and 5,000 validation images, none shared; pixels / 255, nothing fitted |
| 9-12 | Baselines, training, tuning, evaluation | done | 12 networks and 32 public models; no tuning; results above, validation images only |
| 13-16 | Error analysis, final test, deployment (not needed), wrap-up | done | per-image analysis (Part C); official scoring done once; nothing is deployed, so no monitoring plan |

## Approvals
Design doc: https://claude.ai/artifact/6AWaWGnW14eqt7iVmhChze. Kaustav approved the whole design (downloads, measuring the public models on 2,000 official images, the split and the 12 training runs) on 2026-12-17 (thread message "Do it").
- Gate A: approved 2026-12-17
- Gate B: approved 2026-12-17
- Gate C: approved 2026-12-19
(Gate C: Kaustav's message of 2026-12-18 18:39 UTC, "start the remaining tests", in answer to the request to score the 12 networks once on the official images.)

## Contract (step 3)
- Questions: (1) across public models, does stronger flow go with higher robust accuracy once clean accuracy is held fixed? (2) does adversarial training make the flow stronger? (3) are images with weak local flow easier to attack? (4) do robust networks have a smoother pullback metric?
- Flow strength (primary): over the links of the layer-l kNN graph, correlation of link curvature (approximate Ollivier) with the log change in link length, with current length and the change one plain-smoothing step would cause partialled out, minus the same number for matched random noise (`beyond_excess` in flow_metrics.step_test, from the Idea 1 study, whose planted-flow checks gave -0.71 for flow, +0.73 reversed, -0.13 for smoothing, -0.01 for noise; not yet re-checked here); averaged over all layer steps. k=50, 1,000 images, 2 disjoint image draws. More negative = stronger flow.
- Secondary: spread of curvature values in the last third of the layers; the paper's hop-distance coefficient minus its noise null; augmented Forman; k=20.
- Controls: matched noise, shuffled layer order, untrained networks, plain smoothing of the points, random-label kNN check; neighbour class purity and input-gradient size as non-Ricci predictors.
- No pooling of feature maps: pooling to 4x4 instead of 8x8 moved single-layer coefficients by up to 0.37.

### Part A: public models (measurement only, nothing trained)
- WRN-28-10 (21 listed models) first, WRN-34-10 (22) as the repeat. Same architecture inside each family, so size is held fixed.
- Outcome: published AutoAttack robust accuracy at 8/255; PGD-20 on our images as a check.
- Main test: partial Spearman correlation given clean accuracy, models with robust accuracy above 5% only (19 and 21), so that the few non-robust ones cannot create the result; all models as a secondary view.
- Power: 80% for |rho| of about 0.63 and 0.60 per family, 0.45 for both together. Weaker links can be missed.
- Caveat: models share recipes and extra data, so they are not fully independent; association only.

- CORRECTION 2026-12-17 (told Kaustav the same day): only 16 + 16 = 32 of the 43 listed models have downloadable weights. All but Standard have robust accuracy of about 45 to 68%. With 15 and 16 robust models, 80% power needs |rho| of about 0.70 and 0.68, or 0.51 for both groups together.
- CORRECTION 2026-12-17: the flow measure partials out two smoothing strengths (0.05 and 0.3) instead of one, because pure smoothing of another strength scored up to +-0.5 (check_smooth.py). Changed before any trained model was measured.

- CORRECTION 2026-12-17: the primary measure is now `unique_excess` (semi-partial, same two smoothing strengths removed; fix from the Idea 1 study), because the fully partial form still gave pure smoothing sizeable values. Made after seeing the old measure on public models (+0.05 and +0.07 for two of them), before any comparison with robustness. All models are measured with the final form.

- RESULT Part A (2026-12-17, 32 models, results/part_a.txt): no reliable link. Partial Spearman of flow with robust accuracy given clean accuracy, robust models only: -0.57 in WRN-28-10 (n=15, p=0.03, expected direction), +0.31 in WRN-34-10 (n=16, p=0.25), -0.13 together (p=0.49); +0.11 and +0.15 when extra data or activation type is also held fixed. Late-layer curvature spread: +0.19 (p=0.30). The measure is precise (agreement between image draws 0.99). Standard has the strongest flow of all 32 (-0.097) and zero robustness, opposite to the idea.

### Part B: controlled training
- PreAct ResNet-18, 4 arms: standard, Gaussian noise (SD 0.1), PGD adversarial training at 4/255 and at 8/255. 30 epochs, same recipe, crops and flips in all arms. Pilot on seed 100, final seeds 0, 1, 2 (12 networks). Flow measured at 10 checkpoints.
- Yes means: flow more negative under 8/255 than standard on all 3 seeds, by more than the seed-to-seed spread, with 4/255 in between.

- RESULT Part B (2026-12-18, 12 networks, 3 seeds, validation images): NO, the reverse. Flow at the end of training: standard -0.117, noise -0.067, adversarial 4/255 -0.037, adversarial 8/255 +0.005 (seed SD 0.005 to 0.011). Weaker than standard on all 3 seeds in every arm, also with k=20 and augmented Forman. Accuracy under PGD-20 at 8/255: 0.0, 4.1, 37.3, 50.7%. Part of the gap is class separation (8/255 networks separate classes less), but against standard networks at an equal-separation checkpoint the 8/255 flow is still weaker on all 3 seeds (exploratory check).
- The paper's raw coefficient points the other way (standard -0.405, 8/255 -0.447), but after subtracting its noise level it agrees with the main measure (-0.005 vs +0.044).

### Part C: per image, on Part B networks and 4 public models
- Smallest PGD-20 attack size that fools the network, from a grid of 1 to 16 /255, on 1,000 correctly classified images; rank correlation with local flow, given logit margin and neighbour purity.
- Local flow of one image is noisy; its agreement across two neighbour samples is reported first. If it is below 0.5, Part C is called inconclusive.

- RESULT Part C (2026-12-18, results/part_c.csv): little. Given margin and neighbour purity, stronger local flow vs attack size: standard +0.10 to +0.17, noise +0.07 to +0.12, 4/255 -0.05 to -0.02, 8/255 -0.12 to -0.08, robust public -0.07 to -0.04. Margin alone: 0.83 to 0.88 except in standard networks. The 0.8 agreement between context sets is optimistic (they share two thirds of their images).
- Shuffled-layer control, 4 public models (results/shuffled.txt): true order +0.080/-0.087/-0.003/+0.079, shuffled +0.028/-0.043/-0.004/-0.002.

### Part D: pullback metric, on Part B networks
- 200 images: size of the input-to-feature Jacobian and its relative change over a 1/255 step. ReLU networks have jumps, so no exact curvature is claimed.

- RESULT Part D (2026-12-18): yes. Jacobian size relative to feature spread: standard 8.25, noise 1.86, 4/255 1.29, 8/255 1.02; change over a 1/255 step 0.55 vs 0.12 to 0.14. Same order on all seeds for the Jacobian.

### Reasons to stop
- The flow measure varies no more between models than between image draws, or a smoothing-only control explains it: report as a null.

## Planned rules for steps 4-8
- Cleaning: none needed. Preprocessing: pixels / 255, nothing fitted.
- Split: validation is the first 10% of default_rng(0).permutation(50000), same as the earlier studies. Part B choices use validation only; official images scored once after Gate C.
- Part A uses 2,000 fixed official images, because the public models were trained on the training file. Nothing is fitted or selected on them; the analysis above is fixed beforehand.

Model rationale:
- traits: 10 balanced classes, 60,000 images, no dates, no groups
- baseline: chance (10%), an untrained network, and standard training
- candidates: noise augmentation, PGD adversarial training at 4/255 and 8/255
- ruled out: ImageNet models (data not on this laptop, too heavy while shared); tuning per arm (would confound the comparison)
- metric: clean accuracy and PGD-20 robust accuracy; flow strength is the quantity under study

## Measured cost (2 CPU threads, laptop shared)
- PreAct ResNet-18: 15 s for 1,000 images; 24 s per flow measurement with noise null.

## Sharing the GPU
- Start no GPU work until first_round.py has ended. Then wrap every single training run in `flock ~/.ricciflow_gpu.lock <command>` in WSL, one run at a time, releasing the lock between runs so the studies alternate.

- Step 14 final test: 12 networks scored once on 2026-12-19, results/official/; 3-seed means clean / PGD-20 4/255 / PGD-20 8/255: standard 93.5/0.1/0.0, noise 87.1/32.3/4.3, adv4 88.1/66.0/36.2, adv8 81.3/67.2/49.2; within 1.5 points of validation

## Figures
- Figure 01_missingness.png: No column has missing values.
- Figure 02_target_balance.png: label=6 is 10.0% of 60,000 rows, so a majority-class dummy scores 10.0%; the minority share is 10.0%.
- Figure 02_distributions.png: Histograms of 3 numeric features; 1 are strongly skewed (frac_saturated), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with label: pixel_std (0.13); anything above 0.95 is a leakage suspect.
- Figure 02_robustbench_models.png: Public models in the architecture families considered. Only a few have near-zero robustness, so a correlation over all models could rest on those few; the main analysis therefore leaves them out.
- Figure 02_untrained_flow.png: Layer Ricci coefficient of an untrained PreAct ResNet-18 against a null that only adds random noise to the same points; bars are SD over 3 networks and 2 image draws. A negative coefficient appears without any learning, so the study has to use the difference from the null.
- Figure 04_split_sizes.png: Images per class after the shared 90/10 split. Every class keeps at least 450 validation images, enough for two separate sets of 1,000 balanced images for the flow measurement.
- Figure 08_noise_arm.png: Training images as the standard arm sees them (top) and with the Gaussian noise of the noise arm, SD 0.1 (bottom). The objects stay recognisable, so the task is unchanged.
- Figure 12_public_models.png: Flow strength against published robust accuracy for 32 public models. The expected link (robust models further left) does not repeat across the two architecture groups, and the one non-robust model has the strongest flow.
- Figure 12_controlled_training.png: Left: flow during training, mean and SD over seeds. Right: flow and robust accuracy of each finished network. Standard training ends with the strongest flow and no robustness; stronger adversarial training ends with flow near zero.
- Figure 13_single_images.png: For each network, whether images with stronger local flow need a larger attack, once confidence margin and neighbour purity are held fixed. Bars are 95% bootstrap intervals; zero means no extra information.

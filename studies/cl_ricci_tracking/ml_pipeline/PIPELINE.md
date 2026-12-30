# Ricci flow under existing continual-learning methods

Scope: this folder only. The regularizer thread has its own pipeline in ../continual_learning; gates are recorded separately.

## Steps
| # | Step | Status | Result |
|---|------|--------|--------|
| 1 | Data inspection | done | 3 public image sets, 200,000 images, no missing values, no exact duplicates, no image shared by train and official test |
| 2 | EDA | done | classes balanced (MNIST within about 25% of each other, the others exactly); layer Ricci coefficient already near -0.55 in untrained networks |
| 3 | Problem definition | done | contract below, approved by Kaustav 2026-12-16 |
| 4-8 | Cleaning, engineering, split, features, preprocessing | done | no cleaning needed; shared 90/10 split, no image on both sides; pixels divided by 255 |
| 9-12 | Baselines, training, tuning, evaluation | done | 63 of 63 final runs; results in ../RESULTS.md, validation images only |
| 13-16 | Error analysis, final test, deployment (not needed), wrap-up | done | errors sit on early tasks; official means within 0.7 points of validation; nothing is deployed, so no monitoring plan |

## Approvals
Kaustav approved the design, including data split, tuning and training runs, on 2026-12-16 (thread message "Yes I approve"). On 2026-12-16 Kaustav also approved scoring the 63 saved networks once on the official test images.
- Gate A: approved 2026-12-16
- Gate B: approved 2026-12-16
- Gate C: approved 2026-12-16

## Contract (step 3)
- Question: how does each continual-learning method change the network's layerwise Ricci flow on old tasks as new tasks are learned, and does that change track forgetting?
- Tasks: 5 two-class tasks in order (classes 0/1, 2/3, 4/5, 6/7, 8/9), task identity known, one output head per task, shared trunk.
- Benchmarks: Split MNIST and Split Fashion-MNIST (MLP, depth 8, width 25), Split CIFAR-10 (the repo's small CNN).
- Methods: fine-tuning, EWC, SI, LwF, ER, A-GEM; joint training as the upper reference; untrained network as the Ricci reference.
- Measured after every task, on fixed probe images (500 per class, from the validation part) of all 5 tasks:
  1. layer Ricci coefficient (paper definition; approx-Ollivier and augmented Forman, k=50, k=15 as a check);
  2. flow drift: how far the per-image curvature and expansion in each layer moved from their values right after that task was learned;
  3. linear CKA to the same snapshot, as a non-Ricci reference for representation change.
- Accuracy: average accuracy after task 5, forgetting (drop from just after learning), linear-probe accuracy on old tasks.
- Link to forgetting: rank correlation of drift with forgetting across old tasks, within each benchmark, and whether Ricci drift adds anything beyond CKA.
- Seeds: tuning on seed 100 only, final runs on seeds 0, 1, 2.

## Planned rules for steps 4-8
- Cleaning: none needed beyond the checks in step 1. Features: raw pixels. Preprocessing: divide by 255, nothing fitted.
- Split: validation is the first 10% of default_rng(0).permutation(n_train); official test used once for the final accuracies.
- Training: Adam 1e-3, batch 128, 1,000 steps per task, optimizer reset per task, 200 replay images in total, class-balanced.
- Strengths (EWC, SI, LwF) chosen by validation average accuracy on seed 100, then frozen.

Model rationale:
- traits: binary tasks, 200,000 images in total, balanced classes, no dates, no groups
- baseline: chance (50%), an untrained network, and plain fine-tuning
- candidates: EWC, SI, LwF, ER, A-GEM, with joint training as the upper reference
- ruled out: pretrained backbones (the question is about networks trained from scratch, as in the paper); tree models (no layers to measure)
- metric: average accuracy and forgetting; flow drift and layer Ricci coefficient as the quantities under study

- Step 14 final test: 63 networks scored once on 2026-12-16, results/official.json; e.g. CIFAR-10 fine-tuning 62.9, LwF 89.5, joint 90.4

## Figures
- Figure 01_missingness.png: No column has missing values.
- Figure 02_target_balance.png: class_in_task=1 is 50.3% of 200,000 rows, so a majority-class dummy scores 50.3%; the minority share is 49.7%.
- Figure 02_distributions.png: Histograms of 4 numeric features; 0 are strongly skewed (none), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with class_in_task: pixel_mean (0.19); anything above 0.95 is a leakage suspect.
- Figure 01_tasks.png: One raw image per class. Each neighbouring pair of classes is one task, learned in the order T1 to T5.
- Figure 02_untrained_flow.png: Layer Ricci coefficients of untrained networks, bars are SD over 3 networks and 3 probe draws. This is the starting level and the noise that any change during continual learning has to exceed.
- Figure 04_split_sizes.png: Training and validation images per task after the shared 90/10 split. Every task keeps about 1,000 or more validation images, enough for accuracy within about 1 to 2 points.
- Figure 12_flow_vs_forgetting.png: Each method's average change on old tasks against how much it forgot. Joint training forgets nothing although its Ricci flow moves about as much as several methods that do forget; a plain similarity measure (CKA) orders the methods better.
- Figure 12_flow_over_tasks.png: Change of Ricci flow on an old task by how many tasks were learned since. Fine-tuning moves it most right after the next task; by four tasks later LwF and joint training have moved it just as far, although they forget little or nothing.
- Figure 13_errors_by_task.png: Validation error on each task after all five were learned, mean of 3 seeds; 50% is chance. Errors concentrate on tasks learned early by the methods that forget, not on one hard task shared by all methods.

# Idea 8, Option B: does an explicit Ricci-flow layer help point-cloud denoising and completion?

| step | status | result |
|---|---|---|
| 1 Data inspection | done | 14,143 shapes in 5 categories, no bad values; 21 listed in two official splits, 2 ids used in two categories |
| 2 EDA | done | figures listed at the end |
| 3 Problem definition | drafted | contract below, design proposed 2026-12-17 |
| 4-8 Preparation | done | dropped 525 shapes under 2,048 points and all repeats (14,143 -> 13,595); among sampled shapes 230 near-copies across splits dropped; centred, radius 1; 3,000 train, 457 validation, 750 held-out |
| 9-12 Baseline, training, tuning, evaluation | done | validation: Ricci layer does not pass the rule on either task |
| 13-16 | todo | held-out scoring waits for Gate C |

- Gate A: approved 2026-12-17
- Gate B: approved 2026-12-17
- Gate C: pending

## Contract (draft)
- Question: does a network with a Ricci-flow layer restore shapes better than the same network without it, and is the curvature the reason?
- Denoising: 1,024 points with Gaussian noise (training noise drawn from 1-3% of shape radius) -> clean shape. Scored at 1, 2 and 3%, plus 5% as an unseen level.
- Completion: hide the 25-50% of a shape nearest a random viewpoint, keep 1,024 points -> full 2,048 points. This stands in for PCN; scores are not comparable with published PCN tables.
- Data: ShapeNet part-segmentation release (2,048 points per shape). Airplane, car, chair, lamp, table; up to 600 train, 100 validation, 150 held-out shapes each, taken inside the official split. Duplicates across splits are checked by shape id and by geometry.
- Metric: Chamfer distance (primary). Secondary: distance from output to the clean shape only, evenness of point spacing, time per step.

Model rationale:
- traits: 3,000 training shapes, 5 balanced categories, 2,048 points each, no dates; repeated shapes grouped by id and geometry
- baseline: noisy input left as is (denoising), and the same network without a flow layer (both tasks)
- candidates: small EdgeConv denoiser (56k parameters) and PCN-style completer (1.3M), each with the six layer versions below
- ruled out: large point transformers and diffusion models (GPU shared by 8 studies); pretrained networks (would blur what the layer adds)
- metric: Chamfer distance primary; distance to the clean shape and evenness of spacing secondary

## Arms (same network, same parameter count, 3 seeds)
1. none: no flow layer
2. ricci: edge length target d(1 - eta*curvature)
3. uniform: every edge pulled equally, i.e. ordinary smoothing
4. shuffled: real curvature values given to the wrong edges
5. flipped: anti-Ricci
6. random: random move of the same size
Step size eta is learned but kept positive, so the flipped arm cannot turn back into the Ricci arm.

## Decision rule, fixed before training
- Curvature helps only if ricci beats none AND uniform AND shuffled on Chamfer, in all 3 seeds, for that task.
- If it beats none but not uniform or shuffled, the benefit is smoothing, not Ricci flow.
- Learning rate and starting eta are chosen on validation shapes with a separate seed (100), same budget per arm. Held-out shapes are scored once.

## Layer
Graph: symmetrised 16-nearest-neighbour graph on point positions, curvature: the repo's approximate Ollivier formula, detached. Placed after EdgeConv blocks 1 and 2 and on the output points (denoiser); on coarse and fine points (completion).

## Checks done without training
See results/bare_flow.csv (check_layer.py) and diagnose.py.

## Measured cost (RTX 5050, batch 16, shared with the running sweep)
Denoise 113 ms/step without the layer, 202 with. Completion 53 without, 219 with. Peak GPU memory 2.7 GB.
Bare-step result (2026-12-17, 6 fresh clouds per cell, step size and count picked on separate clouds): at 2-3% noise ordinary smoothing lowers Chamfer 2-8%, shuffled curvature 1-6%, the Ricci step 0-0.3%. The Ricci step does move points toward the surface (about 8% closer at eta 0.5), but tight groups have the highest curvature, so it clumps points (correlation of curvature with edge length about -0.8).
Planned length: 4,000 steps per run, 36 final runs, plus tuning. About 8 h of final runs at the measured speed, about 12 h with tuning.

## Sharing the GPU with the other studies
Wrap each single training run in `flock ~/.ricciflow_gpu.lock <command>` (WSL), one run at a time, releasing the lock between runs. Start only after first_round.py has ended, and only once Gate B is approved.

## Log
- 2026-12-17: Kaustav approved the design and the download of shapenet_part_seg_hdf5_data.zip ("Do it"). This is not Gate A: that follows the data inspection and its figures.
- 2026-12-17: Stanford's ShapeNet server does not answer (4 tries, connection timeout). Asked Kaustav to approve a mirror: Hugging Face cminst/ShapeNet, shapenetcore_partanno_segmentation_benchmark_v0_normal.zip, 707 MB (has shape ids and normals). Fallback: antao97/PointCloudDatasets on Tsinghua Cloud, 338 MB.
- 2026-12-17: first_round.py has finished, so the GPU queue (flock) is open.
- Figure 01_missingness.png: No column has missing values.
- Figure 02_target_balance.png: category=table is 37.2% of 14,143 rows, so a majority-class dummy scores 37.2%; the minority share is 6.3%.
- Figure 02_distributions.png: Histograms of 8 numeric features; 2 are strongly skewed (n_points, n_unique), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with category: ext_x (0.55); anything above 0.95 is a leakage suspect.
- Figure 01_samples.png: Three training shapes per category, 2,048 points each. Shapes look intact, with thin parts such as chair legs and lamp poles that smoothing can easily damage.
- Figure 02_points_per_shape.png: Points per raw shape. Shapes left of the dashed line (under 2,048 points) are dropped; almost all of them are lamps, so results cover the more detailed lamps only.
- Figure 04_task_inputs.png: What the networks receive. Top row is the target; below are the noisy inputs and the partial inputs built from the same shape.
- Figure 04_subset_sizes.png: Shapes kept per category and split after removing repeats and near-copies across splits. Training is balanced, so no category dominates.
- 2026-12-17: mirror approved ('yes') and downloaded, checksum matches the one published. subset.npz sha256 30deeb85e9cc87c8cd543d7e2b5978290635dd27ac37138534b01b444d6c3ebe (freezes the held-out shapes).
- Validation has fewer than the planned 100 shapes per category (81-98): near-copies removed, cars have only 81.
- 2026-12-17: Kaustav approved the prepared data and the training ("Do it"). Covers Gates A and B. Held-out shapes are scored once, after he sees the validation results (Gate C).
- Tuning plan: seed 100, 1,000 steps, 4 settings per arm (layer arms: learning rate 1e-3 or 3e-3 x starting eta 0.1 or 0.5; no-layer arm: learning rate 5e-4, 1e-3, 2e-3, 3e-3), chosen on validation Chamfer. Final: 4,000 steps, seeds 0, 1, 2.
- GPU turns: the four 1,000-step tuning settings of one arm run as one turn (about one final run long); each final run is one turn. Resume with launch.ps1.
- Figure 12_validation.png: Change in Chamfer distance against the same network without a layer, on validation shapes. Dots are the 3 seeds, bars their mean. The Ricci layer sits on zero for both tasks, so it changes almost nothing.

## Validation results (36 of 36 runs, finished 2026-12-20 02:39 IST)
Change in Chamfer against no layer, seeds 0/1/2:
- Denoising (1-3% noise): ricci +0.08/+0.06/0.00%, uniform +0.13/+0.44/+0.02, shuffled +0.08/-0.19/+0.04, flipped +0.09/+0.23/+0.09, random +0.14/-0.13/0.00. Seed-to-seed spread of the no-layer network: 0.23%.
- Completion: ricci +0.56/+0.04/-0.03%, uniform +0.26/-0.41/-1.26, shuffled +0.54/+1.64/-0.13, flipped +0.56/-0.01/-0.47, random +0.89/+1.43/-0.19. Seed spread: 0.93%.
- Ricci loses to uniform smoothing on all 3 completion seeds (0.30, 0.45, 1.25%). Rule not met on either task.
- The denoiser turned the learned Ricci step size down to 0.02-0.08. Cost: 1.8x (denoise) to 3.7x (completion) training time, partly on a shared GPU.

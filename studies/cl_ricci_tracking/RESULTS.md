# How Ricci flow behaves under existing continual-learning methods

3 seeds (0, 1, 2), 5 two-class tasks, 63 runs. Validation images unless stated.
Full design: ml_pipeline/PIPELINE.md. Tuning: results/tuning.md. Per-task numbers: results/units.csv (made by analyse.py).

## Official test images (scored once, 2026-12-16)

Mean of 3 seeds, standard deviation in brackets. Final accuracy, then forgetting. The 3-seed means differ from validation by at most 0.7 points. Ricci flow and CKA were measured on validation images only.

| Method | MNIST | Fashion-MNIST | CIFAR-10 |
|---|---|---|---|
| Fine-tuning | 70.2 (3.4), 36.5 (4.4) | 76.0 (3.7), 28.8 (4.5) | 62.9 (5.0), 34.9 (6.5) |
| EWC | 69.8 (2.0), 32.8 (3.9) | 81.8 (17.3), 20.5 (21.9) | 78.9 (0.4), 6.6 (0.8) |
| SI | 68.4 (5.6), 38.6 (7.2) | 75.1 (8.4), 27.6 (11.8) | 75.8 (1.7), 4.3 (2.3) |
| A-GEM | 92.9 (2.8), 8.0 (3.7) | 88.6 (3.0), 12.7 (3.4) | 72.5 (1.5), 22.6 (2.0) |
| Replay (ER) | 90.3 (3.7), 11.2 (4.6) | 97.4 (0.8), 2.0 (1.1) | 79.5 (2.4), 14.0 (2.7) |
| LwF | 97.6 (1.1), 1.8 (1.3) | 97.8 (0.8), 1.5 (1.1) | 89.5 (0.3), 1.6 (0.3) |
| Joint | 98.9 (0.1), -0.1 (0.2) | 99.0 (0.0), -0.2 (0.0) | 90.4 (0.2), -1.2 (0.6) |

## Per method, validation images (mean of 3 seeds; old tasks T1-T4 at the end, compared with just after each was learned)

"Flow change" is the change of each image's curvature and neighbourhood expansion, in units of their normal spread between images, averaged over layers (approx-Ollivier, k=50). "Features" is forgetting measured by a fresh linear classifier on the last hidden layer.

| Split MNIST | final accuracy | forgetting | forgetting, features | flow change | 1 - CKA |
|---|---|---|---|---|---|
| Fine-tuning | 70.3 | 36.2 | 14.1 | 1.78 | 0.45 |
| EWC | 69.3 | 33.5 | 4.3 | 1.62 | 0.25 |
| SI | 68.5 | 38.2 | 9.8 | 1.63 | 0.35 |
| A-GEM | 93.0 | 7.8 | 4.2 | 1.82 | 0.26 |
| Replay (ER) | 90.5 | 10.8 | 4.5 | 1.61 | 0.18 |
| LwF | 97.8 | 1.4 | 0.4 | 1.50 | 0.08 |
| Joint | 98.9 | -0.3 | -0.1 | 1.59 | 0.10 |

| Split Fashion-MNIST | final accuracy | forgetting | forgetting, features | flow change | 1 - CKA |
|---|---|---|---|---|---|
| Fine-tuning | 76.0 | 29.0 | 9.0 | 1.91 | 0.27 |
| EWC | 82.0 | 20.4 | 0.9 | 1.07 | 0.07 |
| SI | 75.1 | 28.0 | 1.9 | 0.89 | 0.15 |
| A-GEM | 88.5 | 13.1 | 2.8 | 1.37 | 0.21 |
| Replay (ER) | 97.3 | 2.2 | 1.8 | 1.30 | 0.19 |
| LwF | 97.9 | 1.5 | 0.4 | 1.12 | 0.12 |
| Joint | 99.3 | -0.2 | -0.3 | 1.31 | 0.09 |

| Split CIFAR-10 | final accuracy | forgetting | forgetting, features | flow change | 1 - CKA |
|---|---|---|---|---|---|
| Fine-tuning | 62.9 | 34.7 | 12.7 | 1.12 | 0.37 |
| EWC | 79.2 | 6.5 | 0.3 | 0.59 | 0.08 |
| SI | 75.2 | 3.8 | 0.7 | 0.57 | 0.08 |
| A-GEM | 72.8 | 22.3 | 8.0 | 1.06 | 0.29 |
| Replay (ER) | 79.4 | 14.2 | 6.5 | 0.98 | 0.24 |
| LwF | 89.5 | 1.8 | 0.4 | 0.89 | 0.09 |
| Joint | 90.5 | -1.2 | -1.1 | 0.92 | 0.10 |

## Findings
1. **The paper's layer Ricci coefficient barely reacts.** Averaged over layers it stays between -0.42 and -0.62 for every method after every task, close to its value before training (about -0.55).
2. **The flow underneath does move, in every method.** Four tasks later it has moved as far under LwF and joint training, which forget little or nothing, as under fine-tuning.
3. **Flow change tracks forgetting only loosely.** Rank correlation over old tasks (95% interval, resampling runs): MNIST +0.31 [+0.18, +0.44], Fashion-MNIST +0.35 [+0.08, +0.57], CIFAR-10 +0.38 [+0.10, +0.61]. For CKA: +0.74, +0.46, +0.74.
4. **Beyond CKA, flow change adds no reliable information.** Rank correlation with forgetting once CKA is accounted for: MNIST -0.07 [-0.23, +0.15], Fashion-MNIST +0.12 [-0.11, +0.37], CIFAR-10 -0.44 [-0.52, -0.14]. The CIFAR-10 sign is the opposite of what "flow change means forgetting" predicts.
5. **EWC and SI hold the flow most still on Fashion-MNIST and CIFAR-10, yet LwF keeps more accuracy** on all three benchmarks while letting the flow move more there.
6. **Much of the forgetting is in the old output heads, not the features**: a fresh linear classifier loses far less than the old head.

## Limits
- 3 seeds and small networks (width-25 MLP, small CNN). EWC on Fashion-MNIST varies a lot between seeds (standard deviation 22 points).
- The images used here also chose the strengths of EWC, SI and LwF (on a separate network seed).
- EWC and SI on CIFAR-10 partly avoid forgetting by learning new tasks less well (84% and 78% just after learning, against about 91% for the others).
- "Flow change" is a measure defined for this study before the final runs; the paper defines only the coefficient. Augmented Forman curvature (k=50) and k=15 give similar correlations.
- These are correlations between methods and tasks, not proof that changing the flow would or would not cause forgetting.

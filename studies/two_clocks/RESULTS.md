# Idea 5: depth and training time as two clocks (17 Dec 2026)

24 final networks on CIFAR-10, 3 seeds per setting, measured on 1,000 validation images. Official test images were not used, by Kaustav's decision on 18 Dec 2026, so all accuracies here are validation accuracies. Learning rates were chosen on the same 5,000 validation images, with a separate seed, so they may be slightly optimistic. Intervals are 95% over 3 seeds, so they are rough.

## Answers against the rules fixed before training
| Question | Answer | Evidence |
|---|---|---|
| 1. Is training a Ricci-like flow at the last layer? | **No** | The basic measure passes its rule in two networks but is tiny, and nothing is left once smoothing is removed |
| 2. Can depth and training time be swapped? | **Not in general** | Fails on ResNet-20 (seed 0 reaches 0.73 and the lowest cross-seed value is 0.53; the bar was 0.8). Holds in the no-shortcut network and the ViT |
| 3. Does a larger learning rate bring the match earlier? | **No, the opposite** | Larger rates match later steps on all 3 seeds |
| 4. Does early geometry forecast final accuracy? | **Not tested** | It was conditional on question 2 |

## 1. Flow over training time
Link-length coefficient between successive checkpoints, minus matched noise, k = 50:

| Network | Forwards | Backwards | Beyond smoothing |
|---|---|---|---|
| ResNet-20 | -0.06 ± 0.04 | -0.04 ± 0.01 | 0.00 ± 0.07 |
| No shortcuts | -0.07 ± 0.03 | -0.04 ± 0.04 | -0.01 ± 0.01 |
| ViT | -0.07 ± 0.08 | -0.02 ± 0.08 | -0.07 ± 0.07 |
| ResNet-20, random labels | -0.01 ± 0.02 | -0.02 ± 0.05 | +0.04 ± 0.02 |

- A curvature-driven step planted into untrained features scored -0.55 to -0.73 on the first measure.
- The rule for "Ricci-specific" was below -0.30. No network comes close.
- The first measure reaches -0.13 to -0.17 after step 1,000, but is also negative backwards there, so it is not a clear one-way flow.
- The paper's own coefficient, minus matched noise, averages +0.05 ± 0.08 for ResNet-20, +0.04 ± 0.10 for the no-shortcut network and -0.09 ± 0.05 for the ViT.

## 2. Depth-time map
For each layer of the trained network: the checkpoint whose last layer is most similar (CKA). Rank correlation between layer and matched step, lowest of the seeds or seed pairs (bar 0.8):

| Network | Same seed | Across seeds | Class averages removed, same seed |
|---|---|---|---|
| ResNet-20 | 0.73 | 0.53 | 0.73 |
| No shortcuts | 0.84 | 0.84 | 0.84 |
| ViT | 0.98 | 0.94 | 0.98 |

- The ViT match is gradual: first layer about step 65 to 95, middle layer about 3,100 to 5,200, last block at the end of training.
- In the convolutional networks most layers share one early step (about 130 to 320), and the last two or three jump to late steps. That is a step, not a smooth exchange.
- The matches are partial: average similarity at the best checkpoint is 0.56 to 0.86 in the convolutional networks and 0.67 to 0.96 in the ViT.
- Shuffled checkpoints beat or equal the real order in 19% of shuffles for ResNet-20 seed 0 and 18% for no-shortcut seed 1; under 5% for the other seven networks.
- The ViT has no version without shortcuts here, so shortcut copying cannot be ruled out for it.
- Distances between curvature distributions do not give a consistent match in the convolutional networks.

## 3. Learning rate (ResNet-20)
Geometric mean of the matched step over layers, seeds 0 / 1 / 2: one third of the rate 239 / 133 / 72; chosen rate (0.1) 253 / 165 / 175; three times 722 / 695 / 388.

## Accuracy (validation, mean of 3 seeds)
ResNet-20 90.6%, no shortcuts 88.1%, ViT 81.0%. Learning-rate variants: low 89.2%, high 89.7%, constant 79.8%. Random labels stay near 10% even on training images, so that control shows unstructured training, not memorisation.

## Checks made after seeing the results
- Batch normalisation: measuring the convolutional networks with batch statistics instead of running averages gives the same picture (ResNet-20 seed 0 still 0.66; the high learning rate still matches later).
- A stricter smoothing correction, which stays within -0.02 to +0.04 for smoothing planted into trained features, scores planted flow -0.21 to -0.58 and real training steps -0.02 to +0.03 (ResNet-20), about 0 (no shortcuts), -0.03 to -0.09 (ViT).
- Planted flow mixed with smoothing can score as weakly as -0.06, so a small curvature effect in the ViT cannot be excluded.

## Limits
One dataset, small networks, 30 epochs, 3 seeds, approximate Ollivier curvature, averaged features per layer.

## Files
analyse.py, analyse_map.py (main analysis), sensitivity.py and sens_unique.py (later checks), results/ (all numbers), ml_pipeline/PIPELINE.md (design, rules, approvals).

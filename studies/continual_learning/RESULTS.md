# Does keeping the Ricci flow prevent forgetting? Results, 2026-12-16

Five two-class tasks in order, one output layer per task, 3 final seeds per cell. Average accuracy (%) after task 5.

| Method | Fashion-MNIST | MNIST | CIFAR-10 | images scored |
|---|---|---|---|---|
| Joint training | 99.0 | 98.9 | 90.4 | official |
| LwF | 97.8 | 97.6 | 89.5 | official |
| Replay, 200 stored images | 97.4 | 90.3 | 79.5 | official |
| A-GEM, 200 stored images | 88.6 | 92.9 | 72.5 | official |
| EWC | 81.8 | 69.8 | 78.9 | official |
| SI | 75.1 | 68.4 | 75.8 | official |
| Keep features, stored images | 97.6 | 88.1 | 79.7 | official |
| Keep features, new images | 88.8 | 80.2 | 84.4 | official |
| Keep all distances, stored images | 87.0 | 87.7 | 79.6 | official |
| Keep all distances, new images | 70.2 | 61.9 | 74.1 | official |
| **Ricci flow, stored images** | 81.4 | 79.7 | 82.8 | official |
| Same without curvature, stored images | 84.5 | 93.6 | 82.1 | official |
| **Ricci flow, new images** | 73.2 | 70.4 | 71.2 | official |
| Same without curvature, new images | 81.2 | 66.2 | 78.1 | official |
| Plain fine-tuning | 76.0 | 70.2 | 62.6 | official |

The first six rows come from the tracking study (cl_ricci_tracking/results/official.csv), which scored its own runs once with Kaustav's approval there. Official and validation averages differ by less than 1 point throughout. EWC on Fashion-MNIST varies a lot between seeds (standard deviation 17 points).

Paired over 9 runs (3 benchmarks x 3 seeds), official images, mean and 95% interval:
- Ricci minus the same loss without curvature: -5.5 +- 7.4 (stored images), -3.6 +- 7.1 (new images)
- Ricci minus plain fine-tuning: +11.7 +- 12.5 (stored images), +2.0 +- 5.9 (new images)

Was the flow kept? Change of old tasks' curvature, fine-tuning against Ricci on new images: CIFAR-10 2.04 against 0.08, MNIST 9.66 against 0.34, Fashion-MNIST 7.38 against 5.61 (the tuned strength there was tiny).
Fresh linear classifier on old tasks, official images: Ricci 85 to 98%, fine-tuning 78 to 90%.

Limits: strengths were tuned on one noisy seed, so the curvature comparison uses different strengths for the two losses; small networks; 3 seeds.
Files: results/final, results/official_scores.json, results/drift.json, results/accuracy.png, results/flow_kept.png.

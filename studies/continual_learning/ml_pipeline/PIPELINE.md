# Does preserving Ricci flow prevent catastrophic forgetting?

Status of the 16 steps
| step | status | result |
|---|---|---|
| 1 Data inspection | done | Split MNIST, Split Fashion-MNIST, Split CIFAR-10: no duplicates, no image shared between train and held-out, classes balanced |
| 2 EDA | done | 3 figures in figures/, explained below |
| 3 Problem definition | done | contract below |
| 4-8 Preparation | done | 10% of train held back for tuning, every image in exactly one part, pixels divided by 255, nothing fitted |
| 9-12 Baselines, training, tuning, evaluation | done | 3 benchmarks, 9 methods here and 7 in the tracking study, 3 final seeds each; tables from summarize.py |
| 13-14 Error analysis, held-out results | todo | |
| 15-16 | not applicable | research experiment, nothing is deployed |

- Gate A: approved 2026-12-16
- Gate B: approved 2026-12-16
- Notebooks: marimo is not installed in the project environment, so the steps are plain scripts with saved figures.

Both approvals come from Kaustav's "Go ahead" of 2026-12-16 (03:01 IST), which answered whether they approve this forgetting test as designed.

Model rationale:
- traits: images, 45,000 to 54,000 training images per benchmark, two balanced classes per task, no dates, no groups
- baseline: plain fine-tuning (lower line) and joint training (upper line), chance is 50%
- candidates: the repo's MLP and small CNN trained with weight protection, output distillation, replay, feature or relational distillation, or Ricci preservation
- ruled out: pretrained networks (the question is about flow learned in these networks); bigger networks (CPU only)
- metric: average accuracy after task 5, with forgetting and linear-probe accuracy beside it

## Contract
- Question: if learning a new task must keep the network's Ricci flow, is earlier knowledge kept, and is the curvature itself what helps?
- Setting: 5 two-class tasks in order (0/1, 2/3, 4/5, 6/7, 8/9), task-incremental: shared trunk, one output per task, task known when predicting.
- Networks: repo MLP, depth 8, width 25 (MNIST, Fashion-MNIST); small CNN from ricci_training.py (CIFAR-10).
- Training: Adam 1e-3, batch 128, 1,000 steps per task for every method.
- Metrics: average accuracy over the 5 tasks after the last one; forgetting (drop from each task's accuracy just after learning it); linear-probe accuracy on old tasks, which separates lost features from a mismatched old output layer.
- Selection: strengths tuned on seed 100 with the 10% validation images; official held-out images only for the final seeds 0, 1, 2.

## Methods
1. Plain fine-tuning (lower line) and joint training on all tasks (upper line)
2. EWC, SI (protect weights)
3. LwF (keep old outputs on new-task images), replay with 200 stored images
4. Feature distillation and relational distillation (keep features / pairwise distances)
5. Ricci preservation on new-task images (no stored data; compare with LwF)
6. Ricci preservation on the 200 stored images (compare with replay)
7. Ricci preservation without its curvature part (edge lengths only): shows whether curvature adds anything

## Loss (flow_preserve.py)
Frozen copy of the network before each task; on its neighbour graphs, the new network must keep (a) edge curvature and (b) edge expansion at every layer step. Zero when nothing drifts. Strength tuned; its gradient is capped relative to cross-entropy so it cannot swamp it.

## Known blind spot, checked on an untrained network
Shuffling the last hidden layer's units leaves the Ricci flow unchanged (loss 0, against 0.54 for 5% weight noise) while the old output layer's answers change (correlation 0.35 with before). So keeping the flow cannot by itself guarantee old accuracy.

## Figures
- Figure 01_samples.png: Two raw images per class. Each neighbouring pair of classes forms one task, so every task is a two-way choice.
- Figure 02_target_balance.png: Training images per class in each task. Classes are equal in fmnist and cifar10 and close to equal in mnist, so accuracy is a fair metric and 50% is chance.
- Figure 02_class_distance.png: How far apart the average images of the classes are. Small within-task distances mark harder tasks; classes shared in style across tasks are where a new task can overwrite an old one.
- Figure 04_splits.png: Training and validation images per task after holding back 10% of the official training file. Every image lands in exactly one part, so tuning never sees training or official held-out images.
- Figure 12_accuracy.png: Average accuracy over five tasks on validation images, three seeds each. Ricci preservation on new-task images matches plain fine-tuning on the two MNIST sets and is 8 points better on CIFAR-10. With stored images it helps more but is unstable, and the version without curvature does as well.
- Figure 12_flow_kept.png: Each mark is one run (3 benchmarks x 3 seeds). Where Ricci preservation kept the curvature far better than fine-tuning, accuracy through the old output layers still fell, while a fresh classifier on the same features did much better.

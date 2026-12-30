# Idea 7: attention as a random walk

Scope: this folder only. Nothing here trains a model; pretrained models are measured and ablated.
Status: Kaustav approved the design, downloads and full run on 2026-12-17 (thread reply "yes"). No model is trained, so gates B-D are covered by that approval.

## Overlap check: Khan, ICLR 2026 (https://iclr.cc/virtual/2026/10012817)
- Only the abstract was read. OpenReview blocks automated downloads and no other copy was found.
- Already covered there: attention heads as Markov kernels, coarse Ollivier curvature, curvature sign implies
  W1 contraction or expansion of token measures, depthwise trend in GPT-2 and GPT-2-medium, persistent homology.
- Not in the abstract: curvature predicting the change of actual hidden-state distances, confound controls, head roles, ablation,
  training checkpoints. These are the focus here. Recheck against the full text before any novelty claim.
- Also related (abstract only): "On the Ricci Curvature of Attention Maps and Transformers Training and Robustness", NeurIPS 2024 listing.

## Synthetic checks (test_core.py, run 2026-12-17)
- Transport cost matches a linear-programming solver; known cases give curvature 1 and 0.
- Attention unrelated to the update still gives Spearman -0.29 (sd 0.09, 20 trials) between curvature and log distance change,
  because the current distance is in both. Controlling for distance: -0.02 (sd 0.08).
- When the update is attention averaging: -0.81 raw, -0.84 given distance, -0.14 given distance and averaged-state distance.
- test_planted.py (20 trials each; primary number, then the same with a matched-noise update):
  planted curvature-driven update -0.34 vs noise -0.11; update = attention averaging +0.01 vs -0.05; plain smoothing 0.00 vs -0.02.
  So the primary number finds a planted effect and is not fooled by averaging or smoothing. Noise alone can reach about -0.11,
  so a negative value is read only against the matched-noise null. The distance-only version cannot separate curvature from averaging
  (-0.89 vs -0.84) and is never evidence for curvature by itself.
- The Ideas 1 and 5 threads reached the same kind of measure (link-length change, current length and one smoothing step removed,
  matched noise subtracted; step_test/link_coefs in objective_flows/experiments/objective_flows/flow_metrics.py, their numbers not rerun here).
  Use it for the kNN-curvature comparison so results are comparable across ideas; averaged-state distance plays the smoothing role for attention.

## Proposed contract
- Curvature: kappa = 1 - W1(A_i, A_j) / d(i, j), per head and layer; layer value = mean over heads.
- Distance: Euclidean between hidden states after the layer norm that attention reads; raw hidden states as a sensitivity check.
- Outcome: log d at next layer minus log d now. Ricci-like = NEGATIVE correlation with curvature.
- Primary number: within-text, within-layer partial Spearman, controlling for current distance, token gap and averaged-state distance
  (the last asks whether curvature adds anything to plain attention averaging). Raw and distance-only versions also reported.
- Controls: attention rows shuffled between tokens; attention taken from another text; untrained Pythia (step 0); kNN curvature on the same states.
- Matched-noise null (added 2026-12-17, before any data, after the Idea 1 thread reported -0.58 from noise alone on CIFAR-10):
  keep the real attention and states, replace the layer update with random noise of the same per-token size, recompute every number.
- First token excluded from pairs (attention sink).
- Models: GPT-2 small (3 text samples); Pythia-160m training seeds 1, 2, 3 at steps 0, 4,000, 143,000; DeiT tiny and small.
- Data: WikiText-103 validation for exploring and ranking heads, WikiText-103 test for confirming; Imagenette validation, split in two likewise.
- 60 texts x 128 tokens x 100 pairs per model; confidence intervals by resampling texts.
- Heads: rank by primary number on the exploring half; compare with induction, previous-token and duplicate-token scores.
- Ablation: replace head output by its mean. Top 10% flow heads vs bottom 10% vs 20 random sets, loss on the confirming half.
- Rank collapse: effective rank and mean cosine per layer against mean curvature; few layers, so descriptive only.

## Decision rules (fixed before seeing data)
- Flow supported: primary number negative, 95% interval below 0 and below both the shuffled and matched-noise controls, in GPT-2 and all 3 trained Pythia seeds.
- Curvature redundant: negative given distance, but not once averaged-state distance is added.
- Flow not supported: no different from shuffled attention once distance is controlled.
- Head claim supported: top-flow ablation hurts more than bottom-flow and more than 95% of random sets in GPT-2 and all 3 Pythia seeds.

## Downloads needed (about 4.1 GB)
GPT-2 548 MB; Pythia 9 x 375 MB; DeiT 23 + 88 MB; WikiText-103 validation and test 1.4 MB (all Hugging Face);
Imagenette-160 99 MB (fast.ai); transformers package from PyPI, in its own environment so the shared .venv is unchanged.
.bin weights are loaded with weights_only=True.

## Machine rules
- CPU by default, at most 2 threads. If the GPU is used (ablation losses only): not before first_round.py has ended, and each
  single job wrapped as `flock ~/.ricciflow_gpu.lock <command>` in WSL, lock released between jobs.

## Outcome 2026-12-18
All 720 planned measurements and 4 head-removal runs done, plus 180 for random-weight DeiT. Flow rule: not met. Head rule: not met. See ../RESULTS.md.
- Figure 12_flow_test.png: real curvature against shuffled attention and a random-noise update; language models do not beat noise, DeiT does.
- Figure 12_head_removal.png: loss after removing strongest and weakest flow heads, against random sets.

# Idea 3 results: do curvature spikes predict where topology changes?

**Verdict by the rule fixed before the main runs: not supported.** Both tests had to pass. Place failed, timing passed, and the timing pass comes from one dataset.

72 ReLU networks (6 datasets, depth 4/8/16 at width 25, depth 8 at width 100, seeds 0-2) and 18 trained on random labels. Curvature: approximate Ollivier, k = 25 of 1,000 held-out points. Intervals are 95% bootstraps over 18 dataset-seed cells. Full tables: results/main_report.txt, results/main_robustness.txt (rebuilt by analyze.py and robustness.py).

## Place (torn links, the main outcome added after the pilot)
| test | result | passes |
|---|---|---|
| 1a curvature beats length | AUC 0.836 vs 0.852, difference -0.016 [-0.047, +0.014]; ahead in 3 of 6 datasets | no |
| 1b curvature among links of equal length | 0.741 [0.715, 0.765] | yes |
| 1c curvature among links lost anyway | 0.734 [0.706, 0.761] | yes |

- Length also adds to curvature (0.765 among links of equal curvature), so each carries some information of its own.
- Curvature equals plain shared-neighbour overlap: difference 0.000 [-0.002, +0.002]. Nothing here is specific to Ricci curvature.
- At the top of the list curvature does better than length: precision when as many links are flagged as were torn is 14% vs 9% (difference +4.8 points [+0.6, +9.4], interval computed after seeing the results). Both are low.
- Not a product of learning: random-label networks (0.860) and untrained ones (0.926, few scoreable) give curvature AUCs at least as high. Matched noise tears almost no links (0 to 0.1 per transition, against 15 to 321).

## Place (original outcome, full disconnection)
Only 16 of 648 transitions had 10 or more cut links, 12 of them in ring-in-sphere and 1 in MNIST, so this is thin evidence. AUC 0.987 vs 0.974, difference +0.013 [-0.007, +0.032]: fails 1a. Precision 56% for curvature vs 14% for length (difference interval [+15, +69] points, computed afterwards), equal to neighbour overlap again.

## Timing
Planned test: a topology change follows within two layers in 49% of 51 spikes and 12% of other positions, p = 0.005. Passes. The gap expected by chance from which networks spike is already 0.21, the observed gap is 0.37.

Checks added after seeing this result:
- Linked rings alone: 73% vs 23%, p = 0.0002. Without them: 24% vs 11%, p = 0.63. Nested spirals 30% vs 30%, ring in sphere 27% vs 25%.
- Spikes and changes both sit in the early middle layers. Exchanging spikes between seeds at the same layer gives the same gap (p = 0.74). With 3 seeds that check has little power, so it cannot rule an effect out; it shows position alone could explain the result.
- Shared-neighbour overlap gives the same signal (p = 0.006), link length a weaker one (p = 0.056).
- Not specific to learning either: random-label networks pass too (p = 0.006). Untrained ones do not (p = 0.74).

## Limits
- The torn-link outcome was added after the one-seed pilot, whose numbers already showed length ahead in 4 of 6 datasets.
- MNIST, CIFAR and touching spheres have almost no topology changes at k = 25, so timing rests on three shapes.
- This curvature cannot go far below about -0.8, so a true blow-up cannot be seen with it.
- ReLU MLPs only.

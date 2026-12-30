# Idea 7: attention as a random walk. Results, 18 Dec 2026

**Verdict: not supported as a general law.** Under the rule fixed before the run, attention curvature does not drive token distances in a
Ricci-flow-like way in language models. A small effect remains in image transformers (DeiT) and, in an exploratory check, in GPT-2.

Nothing was trained. 60 texts or images per model (30 to rank heads, 30 to confirm), 100 token pairs each, every layer and head.
Numbers are correlations between a pair's curvature and its distance change at the next layer, after removing current distance, position gap
and plain attention averaging. Negative = Ricci-like. Brackets are 95% intervals over texts.

## 1. Does curvature predict distance change?
| Model | real | shuffled attention | random-noise update | passes? |
|---|---|---|---|---|
| GPT-2 | -0.115 | -0.021 | -0.154 | no: noise does better |
| Pythia-160m seeds 1 / 2 / 3, trained | -0.043 / -0.024 / -0.048 | -0.027 / -0.015 / -0.023 | -0.164 / -0.154 / -0.133 | no |
| Pythia-160m, untrained (3 seeds) | -0.051 / -0.043 / -0.045 | about 0 | about 0 | small effect before any training |
| DeiT tiny / small | -0.087 / -0.111 | +0.032 / +0.033 | -0.012 / +0.022 | yes |

![Flow test](ml_pipeline/figures/12_flow_test.png)

## 2. Exploratory follow-up, chosen AFTER seeing the result above
The noise null is negative because tokens differ in how far they move. Controlling move size brings noise close to zero (-0.06 to 0.00). Real minus noise is then:
- GPT-2 -0.080 [-0.096, -0.063]
- trained Pythia +0.015, +0.027, +0.001: nothing Ricci-like on any seed
- untrained Pythia -0.044, -0.041, -0.037
- DeiT tiny -0.075, DeiT small -0.112; DeiT small with random weights (3 seeds) +0.04 to +0.07, so the image effect is learned

Direct attention between the two tokens, shared attention and an explicit averaging step do not explain the effect in GPT-2 or DeiT.
A partial correlation of 0.1 means curvature explains about 1% of the remaining variation. kNN curvature was weaker than attention
curvature in GPT-2 and DeiT on the main number, and about equal in trained Pythia.

## 3. Do flow heads matter?
Removing the 10% of heads with the strongest flow, against the weakest 10% (loss increase):
| Model | strongest | weakest | strongest hurts more than this share of random sets | same, random sets from the same layers |
|---|---|---|---|---|
| GPT-2 | 0.05 | 0.14 | 5% | 11% |
| Pythia seed 1 | 0.54 | 0.22 | 91% | 45% |
| Pythia seed 2 | 0.50 | 0.30 | 95% | 87% |
| Pythia seed 3 | 0.62 | 0.19 | 96% | 95% |

The rule needed more than 95% in all four models: only Pythia seed 3 passes, and GPT-2 goes the other way. Head by head, flow strength is
unrelated to loss cost in Pythia (correlation -0.06 to +0.04) and slightly reversed in GPT-2 (+0.22).

![Head removal](ml_pipeline/figures/12_head_removal.png)

Head strength is a stable property (0.92 to 0.94 rank correlation between two sets of texts). In all four models induction heads lean to the
weak-flow side (+0.28 to +0.42) and previous-token heads to the strong-flow side (-0.21 to -0.32). Head numbers do not control move size, so treat this as a lead.

## 4. Rank collapse
Not answered. Higher curvature goes with larger falls in token diversity in trained models (-0.15 to -0.45 over 12 layers), but that is too few layers
to rely on, a second diversity measure (cosine similarity) disagrees, and GPT-2 and DeiT did not lose diversity before the final norm.

## Limits
- Small models, 128-token texts, one GPT-2 and one of each DeiT. GPT-2's 30 confirming texts were analysed as one sample, not three.
- Changes from the design: 100 random head sets instead of 20, plus same-layer sets; pairs with the same word were excluded (distance 0 in Pythia);
  random-weight DeiT was added. "Raw states" figures in results/summary.md have no noise control, so they are not evidence on their own.
- Khan (ICLR 2026) was read only as an abstract; check the full text before any novelty claim.

Full tables: results/summary.md. Rerun: run_all.sh, then analyse.py, followup.py, followup_noise.py.

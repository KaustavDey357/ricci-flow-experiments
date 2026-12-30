# Idea 2: measure the flow equation directly

## Steps
| # | Step | Status | Result |
|---|------|--------|--------|
| 1 | Data inspection | done | 4 generated surfaces, 2,000 points each, no missing values, no duplicates, smaller class 44-50% |
| 2 | EDA | done | exact curvature known at the input; in untrained networks the Ricci term explains about 0% of the metric change |
| 3 | Problem definition | done | contract below, approved by Kaustav 2026-12-17 |
| 4-8 | Cleaning, engineering, split, features, preprocessing | done | nothing to clean; three independent samples per surface, no shared point, class shares within 2 points of each other |
| 9-12 | Baselines, training, tuning, evaluation | done | 144 of 144 runs; both equations NOT SUPPORTED, see ../RESULTS.md; no tuning |
| 13 | Error analysis | done | fails at every depth and on every surface, not in a few layers |
| 14 | Final test | done | 144 networks scored once; matches validation |
| 15-16 | Deployment, monitoring | not needed | nothing is deployed |

## Approvals
Kaustav approved the design, including the data split and the training runs, on 2026-12-17 (thread message "approved").
- Gate A: approved 2026-12-17
- Gate B: approved 2026-12-17
- Gate C: approved 2026-12-17

## Contract (step 3)
- Question: how much of the layer-to-layer change of the pullback metric does the Ricci term explain, with the right sign?
- Equation, fitted per layer by weighted least squares in a frame where g_l is the identity:
  g_{l+1} - g_l = -2a Ric(g_l) + b g_l + c (dq x dq), q = the network's final logit seen as a function on the surface (task term).
- Surfaces: sphere, torus, two linked tori (one per class), Swiss roll, embedded in 32 dimensions by a random isometry plus 0.15 tanh(.).
- Curvature and metric are exact (third-order derivatives carried through the layers), so the document's finite differences are not needed.
- Second, pre-declared equation: Ric + Hess f instead of Ric, f = -log(data density). Perelman's flow with a fixed measure has this form,
  and the data points are a fixed measure here. Plain Ricci on a surface has no direction, so it cannot explain stretching along one direction; this version can.
- Main number: share of the change left after the uniform part b that the Ricci term explains (R2), read only together with the sign of a.
- Reported next to it: the ceiling for any direction-free term, the share from the task term, the share from a simple "already stretched areas" predictor,
  and the chance level from 99 misplaced copies of the same curvature field.
- Decision rule, fixed before training. SUPPORTED: in step-0.1 residual networks, median share over layers at least 25%, a > 0, above the 95% chance level,
  in all 3 seeds on at least 3 of 4 surfaces. NOT SUPPORTED: median share below 10% on at least 3 of 4 surfaces. Otherwise MIXED. Same rule for the second equation, judged separately.
- One-way quantities: curvature spread times area, Hamilton entropy (only where curvature is positive everywhere), Perelman F (scaled), entropy of the data density.
  Count networks where each moves one way at every layer; compare with untrained networks and with shuffled layer order.
- Bridge to real data: rank correlation of graph curvature (approx-Ollivier, augmented Forman; k = 20, 50, 100 of 2,000 points) with exact curvature at each layer,
  and of the paper's layer Ricci coefficient with its exact counterpart.

## Planned rules for steps 4-8
- Cleaning: none needed. Features: raw 32-dimensional coordinates, no scaling.
- Split: 2,000 training, 1,000 validation, 1,000 test points per surface, sampled independently and uniformly by area.
- Training: full batch, Adam 1e-3, 3,000 steps, seeds 0, 1, 2. No tuning. Networks under 95% validation accuracy are reported separately.
- Networks: width 32. Main: plain depth 10; residual depth 10 with steps 1, 0.5, 0.1. Same total time: residual step 1 depth 5, step 0.1 depth 50.
  Checks on plain and step 0.1: softplus, ReLU, random labels. Untrained copies of everything.

Model rationale:
- traits: binary, 8,000 training points on 4 surfaces, balanced, no dates, no groups
- baseline: majority class, logistic regression, and the untrained network for every geometric measurement
- candidates: plain GELU network and residual GELU networks with steps 1, 0.5, 0.1
- ruled out: ReLU as the main network (its derivatives jump); tree models (no layers to measure)
- metric: share of metric change explained by the Ricci term with the sign of a; accuracy only as a check that the network learned

- Step 14 final test: 144 networks scored once on 2026-12-17, results/final_test.csv; step-0.1 networks 99.3% on average (validation 99.4%)

## Figures
- Figure 01_missingness.png: No column has missing values.
- Figure 02_target_balance.png: label=0 is 52.1% of 8,000 rows, so a majority-class dummy scores 52.1%; the minority share is 47.9%.
- Figure 02_distributions.png: Histograms of 3 numeric features; 0 are strongly skewed (none), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with label: z (0.27); anything above 0.95 is a leakage suspect.
- Figure 01_surfaces.png: The four data surfaces, 2,000 sampled points each, coloured by class. Each class pattern winds around the surface, so the network has to bend the surface to separate the classes.
- Figure 02_input_curvature.png: Exact curvature of each surface before and after the embedding in 32 dimensions. The embedding changes curvature mildly, so the networks start from a known shape.
- Figure 02_untrained_share.png: Untrained networks, median of 3. Solid: share explained by the Ricci term. Dashed: the most any direction-free term could explain on a surface. This is the starting level that trained networks have to exceed.
- Figure 04_split_balance.png: Class shares in the training, validation and test points of each surface. The three parts are independent samples with no shared point and nearly the same class balance.
- Figure 12_share_explained.png: Trained residual networks with step 0.1. Share of the metric change, after uniform rescaling, that each term explains alone; dots are the 3 seeds, each the median over layers. Both Ricci terms stay far below the 25% bar set in advance.
- Figure 13_share_by_layer.png: Step-0.1 networks, mean of 3 seeds, layer by layer. The failure is not caused by a few bad layers: neither Ricci term comes close to the ceiling at any depth.
- Figure 12_one_way.png: Step-0.1 networks, one line per network. After training, curvature spread and density unevenness grow with depth; a smoothing flow would make them fall.
- Figure 12_graph_vs_exact.png: One dot per layer of a trained network. The paper's graph-based coefficient is mostly clearly negative, while the same quantity from exact curvature and exact stretching sits near zero (weakly negative at step 0.1) and does not follow it.

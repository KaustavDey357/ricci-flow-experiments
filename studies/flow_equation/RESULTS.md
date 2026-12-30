# Idea 2: does the metric follow the Ricci flow equation across layers?

**Answer: no, for these networks.** By the rule fixed before training, both versions of the equation are NOT SUPPORTED.
144 networks, 4 surfaces, 3 seeds, 17 December 2026.

## Main result
Trained residual networks with step 0.1, where the idea predicted the best fit. Share of the layer-to-layer metric change
(after uniform rescaling) explained by each term alone; median over layers, mean of 3 seeds.

| Surface | Ricci | Perelman form (Ricci + Hessian of log density) | Task term |
|---|---|---|---|
| Sphere | 0.5% | 3.7% | 10.8% |
| Torus | 0.1% | 1.7% | 22.2% |
| Linked tori | 0.1% | 3.0% | 40.8% |
| Swiss roll | 0.5% | 1.4% | 84.9% |

- Needed for a yes: 25%. Needed for a no: under 10% on 3 surfaces. Both versions are under 10% on all 4.
- Larger steps and plain networks are no better. In plain networks the Ricci share is about 0%.
- Ricci on a surface has no direction, which caps it at about 16-27% here. It reaches 0.3-3% of that cap.
- The Perelman form has the right sign in about 93% of layers and beats its chance level in about 65% of them. It is a real but tiny effect.

## Which way does the geometry move?
In all 12 trained step-0.1 networks the data density becomes more uneven at every single layer (0 of 12 untrained).
Curvature spread grows at 97% of steps. Ricci flow smooths, so it would push both down. Trained networks do the opposite.
Networks trained on random labels behave similarly, so this is not specific to learning real classes.
Hamilton's entropy could not be used: no trained network keeps curvature positive everywhere.

## Does graph curvature agree with exact curvature?
Only partly. Rank correlation at k = 100 (5% of points), median over layers, step-0.1 networks: linked tori 0.57, torus 0.43, sphere 0.28, Swiss roll 0.13.
It falls with depth, to 0.20 at the last layer, and is near 0 in deep plain layers.
The paper's layer Ricci coefficient is negative in 99-100% of layers (median -0.32 to -0.46). The same quantity from exact curvature
and exact stretching has median -0.13 (step 0.1) to -0.01 (plain), and the two do not track each other across layers (rank correlation -0.26 to +0.30).
So a negative coefficient on a kNN graph is not evidence that the metric follows Ricci flow.

## Checks
- Known curvatures, Gauss-Bonnet, autograd and planted flows are all reproduced (check_geometry.py).
- Grids of 48, 96 and 160 points per side give the same Ricci shares (0.29%, 0.28%, 0.28%). The task share is less stable (46%, 43%, 29%).
- Any curve in K instead of a straight line explains about 3.6%. Fitting over 3 layers or input to output does not help (0.2% and 0.4%).
- Softplus, ReLU, 50 layers and 5 layers give the same answer.

## Final accuracy check
Every saved network was scored once on 1,000 unused test points per surface. Step-0.1 networks: 99.3% on average, lowest 98.5% (validation average 99.4%).
Averages of every network type are within 0.5 points of validation. Random-label networks sit at chance (50%), as they should.

## Limits
- Surfaces are 2D, width is 32, classes are 2. In higher dimensions Ricci curvature has a direction and could do more.
- In trained plain networks curvature becomes so extreme that total curvature is not resolved even on the finest grid, so curvature-spread numbers for them are unreliable.
  The near-zero Ricci share there is stable across grids, but it rests on that same extreme curvature.
- The random-label networks only reached 60-70% training accuracy, so they are a partial control.
- One plain random-label network collapsed beyond double precision in one layer; that layer is left out.
- The task term uses the network's own final output, so it partly describes the network by itself. It is a comparison, not an explanation.
- The clipped-curvature, finer-grid, any-curve and multi-layer checks were added after the design was fixed.

Files: results/summary.md (all tables), results/layers.csv, results/recheck.csv, ml_pipeline/figures.

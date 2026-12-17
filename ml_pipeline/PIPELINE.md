# Idea 3: do curvature spikes predict where topology changes?

Branch idea3-curvature-topology, folder idea3_topology. Run in the WSL env (see README lines in curvature_topology/*.py), 2 CPU threads, no GPU.

## Steps
| # | Step | Status | Result |
|---|------|--------|--------|
| 1 | Data inspection | done | 6 two-class sets; no missing values, no duplicates, no point shared by training and held-out parts |
| 2 | EDA | done | classes balanced; measuring tools agree with the repo's code and a textbook loop algorithm; untrained networks never cut |
| 3 | Problem definition | done | contract below, approved by Kaustav 2026-12-17 |
| 4-8 | Cleaning, split, features, preprocessing | done | nothing to clean, nothing fitted; pixels divided by 255; held-out points separate |
| 9-12 | Baselines, training, evaluation | done | 90 of 90 networks, all usable; idea not supported by the rule fixed beforehand, see RESULTS.md |
| 13-16 | Error analysis, final test, wrap-up | done / not needed | exploratory checks in RESULTS.md; official test images never opened; nothing is deployed |

## Approvals
- Gate A: approved 2026-12-17
- Gate B: approved 2026-12-17
- Kaustav's words for both gates: "Go on" (thread, 2026-12-17). The official test set is not used in this study.

## Contract (step 3)
- Question: does strongly negative curvature on a link at layer l tell us which links are cut at layer l+1 (place), and does a drop in the most negative curvature announce a layer where topology changes (timing)?
- Cut link: a kNN link whose two ends are in different connected pieces of the next layer's graph. Topology change: connected pieces of the whole cloud rise, or a class loses a loop (loop = lasts at least 6 hops, set on the known shapes: real loops 10 or more, noise 5 or less).
- Curvature: approximate Ollivier, k = 25 of 1,000 points (primary); augmented Forman, k = 10 and k = 50 (checks).
- Data: linked rings, ring in a sphere, touching spheres, nested spirals (2,000 training points, 1,000 fresh measured points), MNIST 1 vs 7, CIFAR-10 plane vs car (training file only; measured on the shared 10% validation part; official test files never opened).
- Networks: the repo's ReLU MLP. Width 25 at depth 4, 8, 16; width 100 at depth 8. Adam 1e-3, batch 128, 3,000 steps. Seeds 0, 1, 2. 72 trained networks, plus 18 trained on random labels (width 25, depth 8). Each is also measured before training. Pilot on seed 900, never reused.
- Networks under 95% training accuracy (80% for CIFAR) are reported but kept out of the main tests. Random-label networks are exempt from this rule.

## Tests, fixed before training
1. PLACE. For every transition with at least 10 cut links, AUC of curvature and of link length for picking the cut links; averaged within a network, then over dataset-seed cells (bootstrap 95% interval over cells). Passes if all three hold:
   a. curvature beats length: mean difference above 0 with the interval above 0, and ahead in at least two thirds of the datasets that have cuts;
   b. curvature still works among links of equal length (decile-matched AUC, interval above 0.5);
   c. curvature separates cut links from links that were merely lost (AUC, interval above 0.5).
2. TIMING. Spike = the 1st percentile of link curvature falls by more than 2 SD of the layer-to-layer change in the same networks before training. Passes if a topology change within the next two layers is more frequent after a spike than after no spike, p < 0.05 against spikes shuffled among the layers of each network. The single most negative link is reported too.
3. The idea is supported only if both pass. Place alone means "curvature locates cuts", not "spikes announce them".
- Also reported: precision and recall when as many links are flagged as were cut, average precision, shared-neighbour overlap as a second baseline (approximate Ollivier curvature is close to a function of it), cuts among between-class links only, horizon 2, effect of depth and width.
- Controls: shuffled layer order, random labels, untrained networks, random noise that loses as many links as the real layer.
- Not testable: if fewer than 3 datasets have scoreable cuts, the answer is "not testable here", not yes or no.

## What steps 1-2 already show (no training)
- A link being lost is not evidence: curvature picks lost links with AUC 0.67 to 0.87 in untrained networks and 0.61 to 0.85 when points are only shaken by random noise. Hence "cut", not "lost", as the outcome, plus test 1c.
- Untrained networks (18 at k = 25; 6 of them also at k = 10 and 50) and the noise control produced no cut at all.
- Hand-made cuts: only 4 cut transitions with at least 10 links. Curvature AUC 0.95, 0.99, 0.97 (pulled apart) and 0.73 (stretched neck), length 0.74, 0.76, 0.72, 0.24. So the place test can detect an effect.
- Hand-made cuts show no spike: this curvature cannot go far below about -0.8, so it cannot blow up as in true Ricci flow. Test 2 is therefore weak, and a failure there would partly reflect the measure.

## Amendment 2026-12-17, after the seed-900 pilot and before any main run
- Pilot finding: at k = 25 trained networks almost never disconnect the cloud. A few links between misplaced points keep one piece together, so only 1 of 6 networks at k = 25 had even 5 cut links. With the original outcome alone the answer would be "not testable".
- Added outcome, now primary for PLACE: a link is TORN if its ends, neighbours at layer l, are 4 or more hops apart (or disconnected) at layer l+1. At 4 hops the two neighbourhoods no longer overlap or touch: a local pinch-off. The pilot has 10 or more torn links in at least one transition in all 6 datasets.
- Tests 1a-1c apply to torn links unchanged. The matched random-noise step (same share of links lost) tore 0 to 0.4 links per transition in the 6 pilot networks, against 19 to 379 in the real steps, so tearing is not a noise effect and no AUC can be computed under noise. Torn counts under noise are reported next to the real ones.
- Seen in the pilot, so not a blind prediction: link length beat curvature for torn links in 4 of 6 networks.
- The original cut outcome is still scored and reported, with its "not testable" rule. TIMING is unchanged; bursts of tearing (10 or more torn links) are reported as a secondary event.

Model rationale:
- traits: binary, about 34,700 rows over 6 sets, balanced classes, no dates, no groups; each shape has only 2,000 training points, on purpose
- baseline: link length and shared-neighbour overlap for the prediction; untrained and random-label networks for the networks
- candidates: the paper's ReLU MLP at 4 sizes (the network is the object of study, not a competitor for accuracy)
- ruled out: tree or linear models (no layers to measure); CNN and ViT in this round (cost; the known shapes need an MLP)
- metric: AUC for cut links (primary), average precision and precision at the number of cuts (secondary); training and held-out accuracy only to confirm the networks learned

## Figures
- Figure 01_missingness.png: No column has missing values.
- Figure 02_target_balance.png: label=0 is 50.6% of 34,685 rows, so a majority-class dummy scores 50.6%; the minority share is 49.4%.
- Figure 02_distributions.png: Histograms of 3 numeric features; 2 are strongly skewed (norm, coord_std), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with label: coord_std (0.15); anything above 0.95 is a leakage suspect.
- Figure 01_shapes.png: The four known shapes, one colour per class. Their pieces and loops are known, so the measuring tools can be checked against the truth.
- Figure 04_split_sizes.png: Training points and the separate held-out points on which curvature and topology are measured. No point is in both.
- Figure 02_handmade_cuts.png: Shapes we deform by hand, three draws each, to see whether the most negative curvature moves before a known cut. It does not: it sits near its floor (about -0.82), and the squash with no cut shows a bigger dip than either cut.
- Figure 02_untrained_curvature.png: Most negative link curvatures in untrained networks (mean of 3, k=25). This is the layer-to-layer movement that appears with no learning at all.
- Figure 12_results.png: Left: curvature and plain link length pick torn links about equally well (3 seeds, 4 network sizes). Right: topology changes follow curvature spikes clearly only for the linked rings. MNIST, CIFAR and touching spheres have almost no topology changes and are left out on the right.

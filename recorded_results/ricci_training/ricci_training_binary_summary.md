
### circles  (linear probe on raw input: 49.7%)

| arm | seeds | probe acc (last hidden) | kNN acc | head acc | Euclid. flow corr (mean over layers) | paper layer-Ricci coef (mean) | curvature gap (last) | modularity (last) | eff. rank |
|---|---|---|---|---|---|---|---|---|---|
| random net (untrained) | 5 | 84.6 ± 4.4 | 99.1 ± 0.9 | – | 0.00 | -0.4 ± 0.0 | 0.2 ± 0.2 | 0.2 ± 0.0 | 3.93 |
| CE (paper, to 99% train) | 5 | 99.9 ± 0.1 | 99.9 ± 0.1 | 99.8 ± 0.1 | 0.04 | -0.5 ± 0.0 | 0.8 ± 1.0 | 0.5 ± 0.0 | 1.51 |
| Ricci only (no labels) | 5 | 67.5 ± 10.6 | 94.4 ± 1.2 | – | -0.47 | -0.4 ± 0.0 | 0.1 ± 0.1 | 0.1 ± 0.0 | 2.96 |
| Ricci, label-informed curvature | 5 | 99.1 ± 1.4 | 99.9 ± 0.0 | – | -0.37 | -0.4 ± 0.1 | 2.8 ± 0.6 | 0.5 ± 0.0 | 3.36 |
| CE 1000 steps | 5 | 100.0 ± 0.0 | 99.9 ± 0.1 | 100.0 ± 0.0 | 0.04 | -0.5 ± 0.0 | 2.8 ± 2.5 | 0.5 ± 0.0 | 1.72 |
| CE + 0.1·Ricci | 5 | 67.5 ± 9.4 | 94.6 ± 1.5 | 50.0 ± 0.0 | -0.50 | -0.4 ± 0.0 | 0.1 ± 0.1 | 0.1 ± 0.0 | 3.17 |
| CE + 1·Ricci | 5 | 68.3 ± 8.0 | 94.2 ± 2.1 | 50.0 ± 0.0 | -0.50 | -0.4 ± 0.0 | 0.1 ± 0.0 | 0.1 ± 0.0 | 3.10 |

### 4circles  (linear probe on raw input: 82.2%)

| arm | seeds | probe acc (last hidden) | kNN acc | head acc | Euclid. flow corr (mean over layers) | paper layer-Ricci coef (mean) | curvature gap (last) | modularity (last) | eff. rank |
|---|---|---|---|---|---|---|---|---|---|
| random net (untrained) | 5 | 82.7 ± 1.9 | 94.9 ± 0.9 | – | 0.02 | -0.4 ± 0.1 | 0.5 ± 0.1 | 0.1 ± 0.0 | 4.08 |
| CE (paper, to 99% train) | 5 | 96.4 ± 1.2 | 96.6 ± 1.2 | 96.6 ± 1.2 | -0.07 | -0.4 ± 0.1 | 0.2 ± 0.1 | 0.2 ± 0.0 | 1.18 |
| Ricci only (no labels) | 5 | 83.3 ± 1.5 | 94.6 ± 0.6 | – | -0.44 | -0.2 ± 0.0 | 0.5 ± 0.1 | 0.1 ± 0.0 | 2.77 |
| Ricci, label-informed curvature | 5 | 84.3 ± 1.7 | 95.8 ± 0.5 | – | -0.36 | -0.3 ± 0.1 | 0.9 ± 0.1 | 0.1 ± 0.0 | 2.92 |
| CE 1000 steps | 5 | 94.1 ± 3.7 | 93.7 ± 4.5 | 94.0 ± 3.6 | -0.04 | -0.4 ± 0.0 | 0.1 ± 0.1 | 0.2 ± 0.0 | 1.10 |
| CE + 0.1·Ricci | 5 | 83.2 ± 1.5 | 94.3 ± 1.2 | 83.3 ± 1.5 | -0.42 | -0.2 ± 0.1 | 0.5 ± 0.0 | 0.1 ± 0.0 | 2.64 |
| CE + 1·Ricci | 5 | 83.3 ± 1.5 | 94.4 ± 0.5 | 83.3 ± 1.5 | -0.44 | -0.2 ± 0.0 | 0.5 ± 0.0 | 0.1 ± 0.0 | 2.67 |

### cylinders  (linear probe on raw input: 49.8%)

| arm | seeds | probe acc (last hidden) | kNN acc | head acc | Euclid. flow corr (mean over layers) | paper layer-Ricci coef (mean) | curvature gap (last) | modularity (last) | eff. rank |
|---|---|---|---|---|---|---|---|---|---|
| random net (untrained) | 5 | 67.1 ± 5.4 | 76.7 ± 2.0 | – | -0.00 | -0.4 ± 0.0 | 0.0 ± 0.0 | 0.1 ± 0.0 | 4.21 |
| CE (paper, to 99% train) | 5 | 97.1 ± 0.4 | 97.1 ± 0.4 | 97.2 ± 0.4 | -0.07 | -0.4 ± 0.1 | 0.2 ± 0.2 | 0.5 ± 0.0 | 1.97 |
| Ricci only (no labels) | 5 | 56.8 ± 4.9 | 69.5 ± 3.7 | – | -0.53 | -0.4 ± 0.1 | -0.0 ± 0.0 | 0.0 ± 0.0 | 3.61 |
| Ricci, label-informed curvature | 5 | 93.3 ± 3.1 | 96.2 ± 0.9 | – | -0.32 | -0.4 ± 0.0 | 1.0 ± 0.2 | 0.4 ± 0.0 | 3.94 |
| CE 1000 steps | 5 | 97.3 ± 0.5 | 97.3 ± 0.5 | 97.4 ± 0.3 | -0.07 | -0.4 ± 0.1 | 0.2 ± 0.2 | 0.5 ± 0.0 | 1.86 |
| CE + 0.1·Ricci | 5 | 56.8 ± 4.0 | 68.7 ± 1.8 | 50.0 ± 0.0 | -0.52 | -0.4 ± 0.1 | -0.0 ± 0.0 | 0.0 ± 0.0 | 3.74 |
| CE + 1·Ricci | 5 | 59.9 ± 3.1 | 69.5 ± 1.9 | 50.0 ± 0.0 | -0.52 | -0.4 ± 0.1 | -0.0 ± 0.0 | 0.0 ± 0.0 | 3.81 |

### tori  (linear probe on raw input: 68.9%)

| arm | seeds | probe acc (last hidden) | kNN acc | head acc | Euclid. flow corr (mean over layers) | paper layer-Ricci coef (mean) | curvature gap (last) | modularity (last) | eff. rank |
|---|---|---|---|---|---|---|---|---|---|
| random net (untrained) | 5 | 78.1 ± 5.2 | 94.1 ± 1.7 | – | 0.03 | -0.6 ± 0.0 | 0.7 ± 0.1 | 0.3 ± 0.0 | 5.08 |
| CE (paper, to 99% train) | 5 | 98.9 ± 0.5 | 99.0 ± 0.5 | 98.9 ± 0.5 | -0.11 | -0.6 ± 0.0 | 0.5 ± 0.3 | 0.5 ± 0.0 | 2.30 |
| Ricci only (no labels) | 5 | 85.1 ± 4.6 | 97.5 ± 1.4 | – | -0.52 | -0.5 ± 0.0 | 1.2 ± 0.3 | 0.4 ± 0.0 | 4.15 |
| Ricci, label-informed curvature | 5 | 86.5 ± 3.8 | 98.6 ± 0.7 | – | -0.50 | -0.6 ± 0.0 | 1.8 ± 0.4 | 0.5 ± 0.0 | 4.29 |
| CE 1000 steps | 5 | 99.1 ± 0.3 | 99.1 ± 0.3 | 99.1 ± 0.3 | -0.11 | -0.5 ± 0.0 | 0.6 ± 0.2 | 0.5 ± 0.0 | 2.01 |
| CE + 0.1·Ricci | 5 | 99.2 ± 0.3 | 99.2 ± 0.3 | 99.2 ± 0.4 | -0.41 | -0.6 ± 0.0 | 0.7 ± 0.2 | 0.5 ± 0.0 | 2.74 |
| CE + 1·Ricci | 5 | 85.4 ± 5.8 | 97.3 ± 1.3 | 70.8 ± 3.0 | -0.53 | -0.5 ± 0.1 | 1.1 ± 0.3 | 0.4 ± 0.0 | 3.92 |

### mnist17  (linear probe on raw input: 98.7%)

| arm | seeds | probe acc (last hidden) | kNN acc | head acc | Euclid. flow corr (mean over layers) | paper layer-Ricci coef (mean) | curvature gap (last) | modularity (last) | eff. rank |
|---|---|---|---|---|---|---|---|---|---|
| random net (untrained) | 5 | 85.0 ± 5.0 | 83.9 ± 4.6 | – | 0.02 | -0.6 ± 0.0 | 0.3 ± 0.1 | 0.2 ± 0.0 | 4.88 |
| CE (paper, to 99% train) | 5 | 99.0 ± 0.0 | 98.9 ± 0.1 | 99.1 ± 0.2 | -0.20 | -0.5 ± 0.0 | 0.8 ± 0.1 | 0.5 ± 0.0 | 2.45 |
| Ricci only (no labels) | 5 | 73.8 ± 17.7 | 73.2 ± 18.5 | – | -0.22 | -0.2 ± 0.2 | 0.1 ± 0.2 | 0.2 ± 0.2 | 2.30 |
| Ricci, label-informed curvature | 5 | 98.6 ± 0.6 | 98.7 ± 0.7 | – | -0.43 | -0.4 ± 0.1 | 0.2 ± 0.3 | 0.5 ± 0.0 | 2.68 |
| CE 1000 steps | 5 | 99.4 ± 0.1 | 99.4 ± 0.1 | 99.4 ± 0.0 | -0.23 | -0.5 ± 0.0 | 0.2 ± 0.2 | 0.5 ± 0.0 | 1.99 |
| CE + 0.1·Ricci | 5 | 99.2 ± 0.2 | 99.2 ± 0.2 | 99.2 ± 0.2 | -0.45 | -0.5 ± 0.1 | -0.2 ± 0.3 | 0.5 ± 0.0 | 1.97 |
| CE + 1·Ricci | 5 | 96.7 ± 1.0 | 97.0 ± 1.0 | 87.4 ± 16.6 | -0.35 | -0.4 ± 0.1 | -0.1 ± 0.3 | 0.4 ± 0.0 | 2.31 |
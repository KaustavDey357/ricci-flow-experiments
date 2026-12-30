## Primary number (distance, gap and averaged-state distance controlled), mean over layers, 95% interval over texts

| Model | texts | attention curvature | shuffled | matched noise | minus noise | minus shuffled | other text | position added | raw states | kNN curvature |
|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 | 30 | -0.115 [-0.131, -0.098] | -0.021 [-0.032, -0.010] | -0.154 [-0.168, -0.140] | +0.039 [+0.016, +0.062] | -0.095 [-0.115, -0.073] | -0.125 [-0.155, -0.087] | -0.065 [-0.080, -0.049] | -0.055 [-0.074, -0.039] | -0.028 [-0.043, -0.012] |
| Pythia seed 1, trained | 30 | -0.043 [-0.058, -0.029] | -0.027 [-0.039, -0.015] | -0.164 [-0.181, -0.146] | +0.121 [+0.098, +0.142] | -0.016 [-0.034, +0.001] | -0.074 [-0.107, -0.043] | -0.035 [-0.050, -0.021] | -0.054 [-0.065, -0.043] | -0.023 [-0.035, -0.012] |
| Pythia seed 2, trained | 30 | -0.024 [-0.037, -0.011] | -0.015 [-0.028, -0.001] | -0.154 [-0.172, -0.135] | +0.130 [+0.105, +0.152] | -0.009 [-0.026, +0.007] | -0.055 [-0.069, -0.041] | -0.017 [-0.030, -0.005] | -0.043 [-0.061, -0.024] | -0.030 [-0.045, -0.015] |
| Pythia seed 3, trained | 30 | -0.048 [-0.060, -0.034] | -0.023 [-0.034, -0.012] | -0.133 [-0.149, -0.117] | +0.085 [+0.065, +0.104] | -0.025 [-0.041, -0.010] | -0.062 [-0.071, -0.053] | -0.043 [-0.056, -0.030] | -0.061 [-0.086, -0.038] | -0.041 [-0.054, -0.030] |
| Pythia seed 1, early | 30 | -0.036 [-0.049, -0.022] | +0.005 [-0.007, +0.017] | -0.072 [-0.089, -0.056] | +0.037 [+0.016, +0.056] | -0.041 [-0.059, -0.021] | -0.042 [-0.063, -0.022] | -0.038 [-0.052, -0.023] | -0.090 [-0.123, -0.053] | -0.057 [-0.068, -0.045] |
| Pythia seed 2, early | 30 | -0.020 [-0.031, -0.009] | +0.001 [-0.013, +0.016] | -0.060 [-0.078, -0.041] | +0.040 [+0.019, +0.061] | -0.021 [-0.040, -0.003] | -0.019 [-0.030, -0.008] | -0.023 [-0.035, -0.012] | -0.087 [-0.126, -0.052] | -0.053 [-0.067, -0.039] |
| Pythia seed 3, early | 30 | -0.031 [-0.043, -0.018] | +0.004 [-0.007, +0.015] | -0.062 [-0.083, -0.041] | +0.031 [+0.007, +0.057] | -0.034 [-0.051, -0.017] | -0.033 [-0.057, -0.010] | -0.037 [-0.050, -0.025] | -0.103 [-0.140, -0.067] | -0.054 [-0.068, -0.038] |
| Pythia seed 1, untrained | 30 | -0.051 [-0.060, -0.041] | -0.008 [-0.019, +0.002] | -0.004 [-0.013, +0.004] | -0.047 [-0.060, -0.033] | -0.043 [-0.055, -0.031] | -0.043 [-0.064, -0.020] | -0.054 [-0.065, -0.044] | -0.060 [-0.077, -0.041] | -0.004 [-0.017, +0.008] |
| Pythia seed 2, untrained | 30 | -0.043 [-0.055, -0.032] | -0.004 [-0.015, +0.006] | -0.007 [-0.013, -0.001] | -0.036 [-0.049, -0.024] | -0.040 [-0.055, -0.024] | -0.033 [-0.050, -0.016] | -0.047 [-0.059, -0.035] | -0.054 [-0.075, -0.034] | +0.005 [-0.007, +0.015] |
| Pythia seed 3, untrained | 30 | -0.045 [-0.058, -0.030] | +0.001 [-0.012, +0.015] | +0.002 [-0.003, +0.008] | -0.047 [-0.062, -0.032] | -0.046 [-0.064, -0.029] | -0.036 [-0.054, -0.018] | -0.055 [-0.069, -0.040] | -0.058 [-0.069, -0.045] | +0.002 [-0.007, +0.012] |
| DeiT tiny | 30 | -0.087 [-0.107, -0.069] | +0.032 [+0.016, +0.048] | -0.012 [-0.023, -0.001] | -0.076 [-0.097, -0.053] | -0.119 [-0.141, -0.098] | +0.021 [+0.002, +0.041] | -0.089 [-0.108, -0.070] | -0.044 [-0.074, -0.008] | -0.057 [-0.076, -0.039] |
| DeiT small | 30 | -0.111 [-0.129, -0.094] | +0.033 [+0.018, +0.049] | +0.022 [+0.007, +0.036] | -0.133 [-0.155, -0.110] | -0.144 [-0.169, -0.120] | +0.035 [+0.020, +0.050] | -0.113 [-0.130, -0.096] | -0.114 [-0.134, -0.094] | -0.080 [-0.098, -0.064] |
| DeiT small, random weights 1 | 30 | -0.032 [-0.051, -0.014] | -0.030 [-0.049, -0.013] | -0.103 [-0.123, -0.086] | +0.071 [+0.050, +0.092] | -0.002 [-0.020, +0.016] | -0.033 [-0.072, -0.002] | -0.031 [-0.049, -0.012] | -0.234 [-0.288, -0.160] | +0.040 [+0.018, +0.066] |
| DeiT small, random weights 2 | 30 | -0.027 [-0.043, -0.012] | -0.036 [-0.060, -0.014] | -0.104 [-0.122, -0.086] | +0.077 [+0.059, +0.095] | +0.008 [-0.010, +0.027] | -0.063 [-0.134, -0.011] | -0.030 [-0.045, -0.016] | -0.226 [-0.270, -0.161] | +0.072 [+0.048, +0.097] |
| DeiT small, random weights 3 | 30 | +0.004 [-0.010, +0.018] | -0.026 [-0.041, -0.010] | -0.092 [-0.110, -0.075] | +0.097 [+0.081, +0.114] | +0.030 [+0.013, +0.047] | -0.023 [-0.063, +0.012] | +0.006 [-0.009, +0.020] | -0.217 [-0.268, -0.158] | +0.015 [-0.012, +0.041] |

Flow rule met: {'GPT-2': False, 'Pythia seed 1, trained': False, 'Pythia seed 2, trained': False, 'Pythia seed 3, trained': False} -> NOT SUPPORTED

## Weaker versions (real minus matched noise)

| Model | no controls | distance and gap controlled | same, shuffled | averaged-state distance alone (no transport), raw value |
|---|---|---|---|---|
| GPT-2 | -0.062 [-0.088, -0.039] | -0.042 [-0.064, -0.023] | -0.014 [-0.024, -0.004] | +0.120 [+0.104, +0.136] |
| Pythia seed 1, trained | +0.103 [+0.086, +0.121] | +0.128 [+0.106, +0.149] | -0.003 [-0.017, +0.009] | +0.115 [+0.100, +0.131] |
| Pythia seed 2, trained | +0.127 [+0.109, +0.146] | +0.114 [+0.090, +0.136] | -0.004 [-0.017, +0.007] | +0.121 [+0.105, +0.136] |
| Pythia seed 3, trained | +0.120 [+0.102, +0.138] | +0.099 [+0.080, +0.119] | -0.009 [-0.022, +0.001] | +0.130 [+0.117, +0.145] |
| Pythia seed 1, early | -0.044 [-0.074, -0.013] | +0.030 [+0.011, +0.049] | +0.005 [-0.007, +0.015] | +0.116 [+0.102, +0.131] |
| Pythia seed 2, early | -0.055 [-0.089, -0.019] | +0.014 [-0.009, +0.040] | -0.000 [-0.009, +0.009] | +0.122 [+0.104, +0.139] |
| Pythia seed 3, early | -0.069 [-0.101, -0.037] | +0.014 [-0.007, +0.035] | +0.009 [-0.002, +0.020] | +0.119 [+0.105, +0.132] |
| Pythia seed 1, untrained | -0.179 [-0.204, -0.154] | -0.061 [-0.076, -0.044] | -0.002 [-0.014, +0.011] | +0.044 [+0.028, +0.059] |
| Pythia seed 2, untrained | -0.172 [-0.197, -0.146] | -0.061 [-0.076, -0.046] | +0.004 [-0.007, +0.015] | +0.044 [+0.031, +0.056] |
| Pythia seed 3, untrained | -0.173 [-0.204, -0.144] | -0.059 [-0.077, -0.042] | -0.009 [-0.021, +0.003] | +0.043 [+0.032, +0.055] |
| DeiT tiny | -0.397 [-0.436, -0.359] | -0.263 [-0.294, -0.234] | +0.011 [+0.000, +0.023] | +0.171 [+0.152, +0.190] |
| DeiT small | -0.474 [-0.511, -0.438] | -0.380 [-0.410, -0.350] | +0.010 [-0.001, +0.021] | +0.145 [+0.128, +0.163] |
| DeiT small, random weights 1 | +0.013 [-0.003, +0.029] | -0.018 [-0.034, -0.001] | -0.016 [-0.030, -0.002] | -0.006 [-0.019, +0.006] |
| DeiT small, random weights 2 | +0.040 [+0.023, +0.058] | +0.024 [+0.005, +0.044] | -0.014 [-0.028, -0.002] | -0.030 [-0.047, -0.013] |
| DeiT small, random weights 3 | +0.062 [+0.037, +0.086] | +0.038 [+0.018, +0.059] | -0.005 [-0.019, +0.008] | -0.049 [-0.069, -0.029] |

## Primary number minus noise, by layer

GPT-2                      [-0.23, -0.19, 0.09, -0.06, -0.12, 0.11, 0.08, 0.12, 0.22, 0.24, 0.01, 0.2]
Pythia seed 1, trained     [0.17, -0.03, 0.02, -0.04, 0.16, 0.17, 0.41, 0.06, 0.13, 0.14, 0.19, 0.06]
Pythia seed 2, trained     [0.2, -0.03, -0.04, -0.0, 0.17, 0.35, 0.13, 0.31, 0.08, 0.12, 0.18, 0.11]
Pythia seed 3, trained     [0.15, -0.05, -0.05, -0.05, 0.02, 0.27, 0.3, 0.06, 0.04, 0.12, 0.13, 0.08]
Pythia seed 1, early       [-0.19, -0.08, -0.07, -0.15, -0.05, 0.28, 0.62, -0.03, -0.07, 0.23, -0.03, -0.03]
Pythia seed 2, early       [-0.1, -0.05, -0.18, -0.09, 0.09, 0.34, 0.07, 0.32, 0.0, 0.02, 0.13, -0.07]
Pythia seed 3, early       [-0.1, -0.06, -0.13, -0.06, -0.19, 0.17, 0.48, 0.24, 0.04, 0.02, 0.06, -0.08]
Pythia seed 1, untrained   [-0.03, -0.06, -0.06, -0.04, -0.05, -0.05, -0.04, -0.05, -0.06, -0.05, -0.04, -0.03]
Pythia seed 2, untrained   [-0.03, -0.05, -0.03, -0.09, -0.03, -0.05, -0.03, -0.02, -0.04, -0.02, -0.01, -0.04]
Pythia seed 3, untrained   [-0.03, -0.04, -0.05, -0.04, -0.07, -0.06, -0.03, -0.06, -0.06, -0.03, -0.05, -0.04]
DeiT tiny                  [-0.36, 0.13, -0.24, -0.17, -0.15, 0.01, -0.18, -0.08, -0.04, 0.09, 0.0, 0.07]
DeiT small                 [-0.22, -0.13, -0.24, -0.22, -0.07, -0.16, -0.18, -0.18, 0.02, -0.03, -0.07, -0.11]
DeiT small, random weights 1 [0.03, 0.02, 0.07, 0.04, 0.12, 0.09, 0.13, 0.06, 0.04, 0.1, 0.1, 0.04]
DeiT small, random weights 2 [0.0, 0.1, -0.01, 0.09, 0.02, 0.09, 0.11, 0.03, 0.12, 0.15, 0.12, 0.1]
DeiT small, random weights 3 [0.12, 0.06, 0.21, 0.03, 0.06, 0.06, 0.15, 0.16, 0.07, 0.08, 0.1, 0.07]

## Exploring half (validation), primary minus noise: does it repeat?

GPT-2                      +0.033 [+0.016, +0.051]
Pythia seed 1, trained     +0.095 [+0.074, +0.116]
Pythia seed 2, trained     +0.117 [+0.092, +0.143]
Pythia seed 3, trained     +0.085 [+0.061, +0.109]
Pythia seed 1, early       +0.035 [+0.016, +0.053]
Pythia seed 2, early       +0.029 [+0.006, +0.051]
Pythia seed 3, early       +0.028 [+0.008, +0.048]
Pythia seed 1, untrained   -0.036 [-0.051, -0.021]
Pythia seed 2, untrained   -0.059 [-0.071, -0.044]
Pythia seed 3, untrained   -0.043 [-0.056, -0.029]
DeiT tiny                  -0.063 [-0.086, -0.042]
DeiT small                 -0.138 [-0.163, -0.112]
DeiT small, random weights 1 +0.058 [+0.036, +0.082]
DeiT small, random weights 2 +0.067 [+0.040, +0.096]
DeiT small, random weights 3 +0.068 [+0.049, +0.089]

## Heads

GPT-2                      head strength, exploring vs confirming texts: Spearman 0.94; range -0.27 to +0.42; heads negative 31%
Pythia seed 1, trained     head strength, exploring vs confirming texts: Spearman 0.93; range -0.12 to +0.41; heads negative 24%
Pythia seed 2, trained     head strength, exploring vs confirming texts: Spearman 0.93; range -0.38 to +0.38; heads negative 22%
Pythia seed 3, trained     head strength, exploring vs confirming texts: Spearman 0.92; range -0.22 to +0.33; heads negative 28%
Pythia seed 1, early       head strength, exploring vs confirming texts: Spearman 0.94; range -0.27 to +0.60; heads negative 52%
Pythia seed 2, early       head strength, exploring vs confirming texts: Spearman 0.96; range -0.23 to +0.36; heads negative 50%
Pythia seed 3, early       head strength, exploring vs confirming texts: Spearman 0.95; range -0.31 to +0.49; heads negative 53%
Pythia seed 1, untrained   head strength, exploring vs confirming texts: Spearman 0.11; range -0.08 to +0.01; heads negative 97%
Pythia seed 2, untrained   head strength, exploring vs confirming texts: Spearman 0.20; range -0.10 to +0.02; heads negative 87%
Pythia seed 3, untrained   head strength, exploring vs confirming texts: Spearman 0.23; range -0.09 to +0.04; heads negative 95%
DeiT tiny                  head strength, exploring vs confirming texts: Spearman 0.96; range -0.26 to +0.15; heads negative 50%
DeiT small                 head strength, exploring vs confirming texts: Spearman 0.90; range -0.36 to +0.19; heads negative 72%
DeiT small, random weights 1 head strength, exploring vs confirming texts: Spearman 0.47; range +0.01 to +0.17; heads negative 0%
DeiT small, random weights 2 head strength, exploring vs confirming texts: Spearman 0.37; range -0.00 to +0.15; heads negative 1%
DeiT small, random weights 3 head strength, exploring vs confirming texts: Spearman 0.53; range +0.01 to +0.22; heads negative 0%

GPT-2: baseline loss 4.034; loss increase: top +0.045 [+0.039, +0.052]; bottom +0.136 [+0.122, +0.151]; top minus bottom -0.090 [-0.107, -0.075]
  top set hurts more than 5% of rand sets (mean increase of those +0.170, range +0.038 to +0.949)
  top set hurts more than 11% of top_matched sets (mean increase of those +0.140, range +0.022 to +1.132)
  bottom set hurts more than 75% of rand sets (mean increase of those +0.170, range +0.038 to +0.949)
  bottom set hurts more than 53% of bottom_matched sets (mean increase of those +0.249, range +0.044 to +0.957)
  single heads: flow number vs loss cost Spearman +0.22 (negative = stronger flow costs more); layer vs flow number +0.22
  layers of top heads [1, 3, 0, 4, 5, 0, 0, 0, 0, 0, 0, 1], of bottom heads [3, 2, 0, 0, 0, 0, 0, 0, 2, 6, 0, 1]
  induction: score vs flow number Spearman +0.28; top 5 heads 5.5 (score 0.93, flow rank 58%), 6.9 (score 0.92, flow rank 37%), 5.1 (score 0.92, flow rank 62%), 7.10 (score 0.91, flow rank 76%), 7.2 (score 0.84, flow rank 83%)
  previous-token: score vs flow number Spearman -0.30; top 5 heads 4.11 (score 0.99, flow rank 45%), 6.8 (score 0.66, flow rank 84%), 3.7 (score 0.52, flow rank 6%), 2.2 (score 0.49, flow rank 53%), 5.6 (score 0.43, flow rank 43%)
  duplicate-token: score vs flow number Spearman +0.27; top 5 heads 0.5 (score 0.65, flow rank 92%), 3.0 (score 0.63, flow rank 41%), 0.1 (score 0.26, flow rank 70%), 1.11 (score 0.06, flow rank 45%), 0.10 (score 0.06, flow rank 1%)

Pythia seed 1, trained: baseline loss 3.992; loss increase: top +0.539 [+0.516, +0.563]; bottom +0.220 [+0.208, +0.233]; top minus bottom +0.319 [+0.295, +0.343]
  top set hurts more than 91% of rand sets (mean increase of those +0.297, range +0.067 to +0.802)
  top set hurts more than 45% of top_matched sets (mean increase of those +0.552, range +0.179 to +0.955)
  bottom set hurts more than 39% of rand sets (mean increase of those +0.297, range +0.067 to +0.802)
  bottom set hurts more than 53% of bottom_matched sets (mean increase of those +0.240, range +0.138 to +0.491)
  single heads: flow number vs loss cost Spearman +0.02 (negative = stronger flow costs more); layer vs flow number +0.09
  layers of top heads [0, 0, 1, 8, 0, 0, 0, 0, 1, 0, 1, 3], of bottom heads [0, 0, 1, 0, 1, 0, 10, 0, 0, 2, 0, 0]
  induction: score vs flow number Spearman +0.42; top 5 heads 6.2 (score 0.96, flow rank 80%), 4.3 (score 0.78, flow rank 81%), 4.5 (score 0.76, flow rank 86%), 6.5 (score 0.68, flow rank 97%), 5.5 (score 0.66, flow rank 57%)
  previous-token: score vs flow number Spearman -0.32; top 5 heads 3.2 (score 0.95, flow rank 7%), 7.11 (score 0.85, flow rank 13%), 2.4 (score 0.55, flow rank 43%), 1.1 (score 0.54, flow rank 24%), 3.10 (score 0.42, flow rank 38%)
  duplicate-token: score vs flow number Spearman +0.36; top 5 heads 2.1 (score 0.48, flow rank 79%), 0.7 (score 0.45, flow rank 71%), 5.11 (score 0.40, flow rank 87%), 1.3 (score 0.37, flow rank 48%), 6.6 (score 0.06, flow rank 96%)

Pythia seed 2, trained: baseline loss 3.955; loss increase: top +0.504 [+0.465, +0.547]; bottom +0.299 [+0.286, +0.313]; top minus bottom +0.205 [+0.165, +0.249]
  top set hurts more than 95% of rand sets (mean increase of those +0.281, range +0.051 to +1.289)
  top set hurts more than 87% of top_matched sets (mean increase of those +0.350, range +0.116 to +0.622)
  bottom set hurts more than 66% of rand sets (mean increase of those +0.281, range +0.051 to +1.289)
  bottom set hurts more than 80% of bottom_matched sets (mean increase of those +0.237, range +0.103 to +0.458)
  single heads: flow number vs loss cost Spearman -0.06 (negative = stronger flow costs more); layer vs flow number +0.16
  layers of top heads [0, 4, 2, 4, 0, 0, 0, 0, 0, 0, 1, 3], of bottom heads [0, 0, 0, 0, 3, 6, 0, 5, 0, 0, 0, 0]
  induction: score vs flow number Spearman +0.28; top 5 heads 5.4 (score 0.88, flow rank 96%), 4.10 (score 0.81, flow rank 84%), 4.11 (score 0.76, flow rank 85%), 5.6 (score 0.71, flow rank 88%), 5.7 (score 0.66, flow rank 69%)
  previous-token: score vs flow number Spearman -0.21; top 5 heads 3.4 (score 0.91, flow rank 5%), 2.9 (score 0.83, flow rank 76%), 8.7 (score 0.60, flow rank 59%), 2.3 (score 0.49, flow rank 15%), 1.8 (score 0.44, flow rank 54%)
  duplicate-token: score vs flow number Spearman +0.21; top 5 heads 4.8 (score 0.64, flow rank 16%), 1.1 (score 0.57, flow rank 65%), 4.2 (score 0.46, flow rank 74%), 3.5 (score 0.30, flow rank 49%), 6.8 (score 0.29, flow rank 35%)

Pythia seed 3, trained: baseline loss 3.998; loss increase: top +0.625 [+0.598, +0.651]; bottom +0.193 [+0.183, +0.203]; top minus bottom +0.432 [+0.410, +0.456]
  top set hurts more than 96% of rand sets (mean increase of those +0.275, range +0.061 to +0.972)
  top set hurts more than 95% of top_matched sets (mean increase of those +0.274, range +0.067 to +0.831)
  bottom set hurts more than 40% of rand sets (mean increase of those +0.275, range +0.061 to +0.972)
  bottom set hurts more than 63% of bottom_matched sets (mean increase of those +0.191, range +0.083 to +0.353)
  single heads: flow number vs loss cost Spearman +0.04 (negative = stronger flow costs more); layer vs flow number +0.14
  layers of top heads [0, 0, 1, 4, 4, 1, 0, 0, 0, 0, 1, 3], of bottom heads [0, 0, 0, 0, 0, 5, 9, 0, 0, 0, 0, 0]
  induction: score vs flow number Spearman +0.34; top 5 heads 4.6 (score 0.88, flow rank 59%), 6.4 (score 0.86, flow rank 61%), 7.2 (score 0.83, flow rank 20%), 5.7 (score 0.81, flow rank 91%), 5.4 (score 0.77, flow rank 85%)
  previous-token: score vs flow number Spearman -0.32; top 5 heads 3.5 (score 0.93, flow rank 3%), 7.0 (score 0.63, flow rank 36%), 1.10 (score 0.57, flow rank 48%), 3.0 (score 0.56, flow rank 31%), 5.0 (score 0.55, flow rank 78%)
  duplicate-token: score vs flow number Spearman +0.22; top 5 heads 0.1 (score 0.88, flow rank 50%), 1.2 (score 0.60, flow rank 57%), 4.9 (score 0.52, flow rank 69%), 1.5 (score 0.28, flow rank 55%), 6.7 (score 0.05, flow rank 97%)

Head rule met: {'GPT-2': False, 'Pythia seed 1, trained': False, 'Pythia seed 2, trained': False, 'Pythia seed 3, trained': True} -> NOT SUPPORTED

## Token diversity by layer (few layers, descriptive only)

Spearman over layers of mean curvature with the change in log effective rank, and with the change in mean cosine similarity
GPT-2                      rank -0.27 (without last step -0.24), cosine -0.27 (without last step -0.40); curvature first/last 0.25/0.54; effective rank 84 -> 96, after final norm 11
Pythia seed 1, trained     rank -0.45 (without last step -0.42), cosine -0.06 (without last step +0.00); curvature first/last 0.31/0.32; effective rank 79 -> 36, after final norm 45
Pythia seed 2, trained     rank -0.42 (without last step -0.36), cosine -0.28 (without last step -0.25); curvature first/last 0.29/0.35; effective rank 80 -> 52, after final norm 63
Pythia seed 3, trained     rank -0.41 (without last step -0.26), cosine -0.54 (without last step -0.47); curvature first/last 0.31/0.25; effective rank 80 -> 33, after final norm 45
Pythia seed 1, early       rank -0.36 (without last step -0.51), cosine +0.08 (without last step +0.16); curvature first/last 0.35/0.28; effective rank 80 -> 99, after final norm 95
Pythia seed 2, early       rank -0.23 (without last step -0.44), cosine +0.03 (without last step +0.13); curvature first/last 0.35/0.24; effective rank 80 -> 99, after final norm 95
Pythia seed 3, early       rank -0.32 (without last step -0.56), cosine +0.14 (without last step +0.31); curvature first/last 0.35/0.24; effective rank 80 -> 100, after final norm 96
Pythia seed 1, untrained   rank +0.16 (without last step +0.15), cosine -0.87 (without last step -0.89); curvature first/last 0.53/0.54; effective rank 82 -> 79, after final norm 78
Pythia seed 2, untrained   rank -0.01 (without last step -0.13), cosine -0.85 (without last step -0.83); curvature first/last 0.53/0.54; effective rank 82 -> 79, after final norm 79
Pythia seed 3, untrained   rank +0.26 (without last step +0.15), cosine -0.86 (without last step -0.85); curvature first/last 0.53/0.55; effective rank 82 -> 79, after final norm 78
DeiT tiny                  rank -0.34 (without last step -0.40), cosine -0.17 (without last step -0.34); curvature first/last 0.44/0.81; effective rank 78 -> 96, after final norm 97
DeiT small                 rank -0.15 (without last step -0.26), cosine -0.07 (without last step +0.15); curvature first/last 0.49/0.77; effective rank 87 -> 116, after final norm 119
DeiT small, random weights 1 rank -0.34 (without last step -0.30), cosine -0.36 (without last step -0.40); curvature first/last 0.92/0.94; effective rank 50 -> 59, after final norm 59
DeiT small, random weights 2 rank -0.74 (without last step -0.67), cosine -0.41 (without last step -0.34); curvature first/last 0.92/0.94; effective rank 50 -> 61, after final norm 61
DeiT small, random weights 3 rank -0.52 (without last step -0.43), cosine -0.20 (without last step -0.17); curvature first/last 0.94/0.94; effective rank 49 -> 57, after final norm 57

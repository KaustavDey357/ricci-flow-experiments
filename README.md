# Ricci flow experiments

Extensions of *Neural Feature Geometry Evolves as Discrete Ricci Flow* (Hehl, von Renesse, Weber).
The core files and notebooks come from the authors' [public repository](https://github.com/Weber-GeoML/Ricci-Flow_Feature-Geometry), which states no licence; their README is [PAPER_README.md](PAPER_README.md).

## Set up a Linux server

Needs git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and an NVIDIA driver for the GPU studies. `studies/idea3_topology` also needs `g++`.

```bash
git clone https://github.com/KaustavDey357/ricci-flow-experiments.git
cd ricci-flow-experiments
bash setup.sh            # Python 3.12 environment in .venv, MNIST, Fashion-MNIST, CIFAR-10 in data/
source .venv/bin/activate
```

The repo is private, so the server needs a [deploy key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/managing-deploy-keys) or a personal access token.

## What is here

Run each command from the repository root with `.venv` active. Every sweep skips finished runs, so rerunning it resumes.

| Study | Folder | Start it with | Uses |
|---|---|---|---|
| Multiclass networks and Transformers | `experiments/` | `python experiments/first_round.py`, then `python experiments/summarize.py` | GPU |
| Ricci flow as a training objective | `experiments/ricci_training/` | `bash experiments/ricci_training/sweep_binary.sh` (other sweeps sit next to it) | CPU |
| Copying a teacher's flow | `experiments/ricci_training/` | `bash experiments/ricci_training/sweep_flow_match.sh` | CPU |
| Idea 1: training losses | `experiments/objective_flows/` | see below | GPU |
| Idea 2: flow equation | `studies/flow_equation/` | `bash studies/flow_equation/sweep.sh` | CPU |
| Idea 3: curvature and topology | `studies/idea3_topology/` | `bash studies/idea3_topology/run_main.sh` | CPU |
| Idea 5: depth and training time | `studies/two_clocks/` | `python studies/two_clocks/sweep.py`, and `bash studies/two_clocks/measure_all.sh` | GPU |
| Idea 6: robustness | `studies/flow_robustness/` | `bash studies/flow_robustness/sweep_b.sh`, then `finish.sh`; `run.sh zoo.py` downloads the 6.4 GB of public models | GPU |
| Idea 7: attention | `studies/attention_curvature/` | `bash studies/attention_curvature/setup.sh` once (4 GB), then `run_all.sh` | CPU, GPU |
| Idea 8A: flow-matching regularizer | `experiments/flow_regularizer/` | `python experiments/flow_regularizer/sweep.py $PWD/data` | GPU |
| Idea 8B: point-cloud layer | `studies/ricci_pointcloud/` | see below | GPU |
| Continual-learning methods | `studies/cl_ricci_tracking/` | `bash studies/cl_ricci_tracking/sweep.sh` | CPU |
| Preserving flow against forgetting | `studies/continual_learning/` | `python studies/continual_learning/sweep.py 2 mnist fmnist cifar10` | CPU |

The design, decision rules and status of a study are in its `ml_pipeline/PIPELINE.md`, and the findings in `RESULTS.md` where there is one.
Read `PIPELINE.md` before running a scoring script: `final_score.py` and `final_scoring.py` use the official test data, which each study scores once.

**Idea 1** writes to `runs/objective_flows`:

```bash
mkdir -p runs/objective_flows
setsid bash experiments/objective_flows/run_all.sh >> runs/objective_flows/driver.log 2>&1 &
bash experiments/objective_flows/check.sh    # progress
bash experiments/objective_flows/stop.sh     # stop; delete runs/objective_flows/STOP before starting again
```

**Idea 8B** needs `shapenetcore_partanno_segmentation_benchmark_v0_normal.zip` (707 MB, Hugging Face dataset `cminst/ShapeNet`):

```bash
cd studies/ricci_pointcloud && mkdir -p data/download results
# save the zip as data/download/shapenet_hf.zip, then
python prepare.py data/download/shapenet_hf.zip && python subset.py
bash sweep.sh
```

## Results

- New runs write to `results/` inside each study, or to `runs/`. Git ignores both, along with `data/` and all checkpoints.
- `recorded_results/` holds the light output of the finished laptop runs: scores, tables, logs and figures. Checkpoints and raw arrays (about 20 GB) are not in git.
- To extend the `ricci_training` sweeps instead of repeating them, copy the matching folder from `recorded_results/ricci_training/` to `results/`. Don't do this for studies that need checkpoints: the sweeps would skip training and later steps would find no network.

## Settings made for a laptop

- Most scripts use 1 or 2 CPU threads and a few parallel workers. Raise `-P` in the shell sweeps, the worker count in `studies/continual_learning/sweep.py`, and `OMP_NUM_THREADS` or `torch.set_num_threads` to use more cores. `first_round.py` reads `RICCI_CPU_THREADS` (default 6).
- GPU studies take turns through one lock file. To run studies on different GPUs, give each its own: `CUDA_VISIBLE_DEVICES=1 RICCI_GPU_LOCK=/tmp/gpu1.lock bash ...`
- `env.sh` sets the shared paths. `RICCI_PY` selects another Python.

## Branches

`main` combines everything and is the one to run. Each `study/...` branch is a study's original code and history, unchanged, with laptop paths. `paper-original` is the authors' code.
On `main`, the shared `helpers.py`, `ricci_coefficients.py`, `datasets.py` and network files are the multiclass versions, which keep the paper's binary behaviour by default.

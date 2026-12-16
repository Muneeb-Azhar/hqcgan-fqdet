# HQCGAN audit and FQ-Det

Code, pre-registered protocol and per-run results for the paper
**"Hybrid Quantum-Classical Generative Adversarial Networks and Foundation Model Features for Fake Face Detection"**
(Muneeb and Yuan, submitted to *Discover Computing*).

The repository contains two studies:

- **Study 1: reproduction and audit of HQCGAN.** HQCGAN (a DCGAN whose discriminator ends in a six-qubit
variational circuit) is rebuilt from the paper's description and trained next to three classical heads of
comparable size (`classical`, `bottleneck`, `matched`) over ten seeds, then tested on its own generator, on
generators it has not seen and on an external dataset (FFHQ vs StyleGAN).
- **Study 2: FQ-Det.** Frozen CLIP ViT-L/14 and DINOv2-L features feed a small trainable head: a quantum
circuit (Q), the same circuit without entanglement (Q-noent), a classical head with the same parameter count
(C) and a linear probe (LP). The protocol was fixed and hashed before any Study 2 experiment
(`fqdet/PROTOCOL.md`); this is a local record, not a public registry entry.
- **Exploratory analyses (added after peer review, not pre-registered).** A pooled-generator control, front-end
ablations, extra metrics and test sets, low-data diagnostics, a learning-rate check and generator quality
(FD-DINOv2, KID). They do not change any pre-registered result.

## Repository layout

| Path | Contents |
| --- | --- |
| `models.py`, `train.py` | Generator, discriminator with the four heads, training of one arm and one seed |
| `evaluate.py`, `stats.py` | Evaluation protocols (own, shared pool, unseen generators, external) and paired statistics |
| `prepare_data.py`, `prepare_external.py` | Download and prepare CelebA-HQ and the external test set |
| `validate_external.py`, `diagnose_external.py` | Validity checks and diagnosis of the external result |
| `test_quantum_equivalence.py` | Checks the PyTorch circuit against PennyLane `default.qubit` |
| `run_all.py`, `run_all.sh` | Whole Study 1 pipeline in one command |
| `make_figures.py` | Study 1 figures from the saved results |
| `gen_fakes.py` | Generates the fake-image sets of each generator family used by FQ-Det |
| `results.csv`, `stats_*.csv`, `report.md` | Study 1 results: one row per run and protocol, summary and paired tests |
| `external_*.csv` | External-test validation and diagnosis |
| `run_logs.zip` | Per-run training logs (`runs/<arm>_s<seed>/log.json`): original head (`runs`) and LayerNorm head (`runs_ln`, main study). Unzip in place. |
| `data/split_indices.npy` | The fixed 80/20 CelebA-HQ split (indices only) |
| `fqdet/PROTOCOL.md`, `fqdet/PROTOCOL.sha256` | Pre-registered protocol, its SHA-256 hash and the deviations log |
| `fqdet/heads.py`, `fqdet/extract.py`, `fqdet/run.py` | FQ-Det heads, feature extraction and training |
| `fqdet/stats_fqdet.py`, `fqdet/check_heads.py` | Pre-registered statistics; circuit and parameter-count checks |
| `fqdet/results_fqdet.csv`, `fqdet/stats_fqdet.csv`, `fqdet/report_fqdet.md` | FQ-Det results |
| `pooled.py`, `pooled_stats.py` | *Exploratory:* the Study 1 discriminator trained as a plain classifier on the leave-one-family-out data of FQ-Det |
| `pooled_results.csv`, `pooled_per_seed.csv`, `pooled_summary.csv`, `pooled_tests.csv`, `pooled_report.md` | Pooled-control results |
| `fqdet/exploratory.py`, `fqdet/stats_exploratory.py` | *Exploratory:* front-end ablations (FL, BL), log-loss / Brier / FPR at 99.9% TPR, CelebA-HQ vs StyleGAN test, low-data curves and gradient norms, learning-rate check |
| `fqdet/results_exploratory*.csv`, `fqdet/curves_exploratory_*.jsonl`, `fqdet/report_exploratory.md`, `fqdet/figures/exploratory_lowdata.png` | Exploratory results, per-epoch curves and report |
| `fqdet/gen_quality.py`, `fqdet/gen_quality.csv` | *Exploratory:* FD-DINOv2 and KID of every Study 1 generator |

## Checking the pre-registration

```
python fqdet/verify_protocol.py
```

The hash in `PROTOCOL.sha256` was written before any training. It covers the protocol up to and including the
line "(empty at time of writing)" under "Deviations log"; the dated entries below that line were added later and
are clarifications made before any result was seen.

## Installation

Python 3.10 to 3.12 and an NVIDIA GPU are recommended. Install the CUDA build of PyTorch from
https://pytorch.org/get-started/locally/, then:

```
pip install -r requirements.txt
```

## Reproducing the results

**Data.** CelebA-HQ (`korexyz/celeba-hq-256x256`) and the test split of the 140k Real and Fake Faces dataset
(FFHQ vs StyleGAN) are public but are not redistributed here; the scripts download and prepare them.

```
python prepare_data.py --out data             # CelebA-HQ, 128x128, fixed split (seed 42)
python prepare_external.py --raw external_data/raw --out external_data
```

**Study 1** (4 arms x 10 seeds, LayerNorm head as in the paper's main results):

```
python run_all.py --head-norm layernorm --runs runs_ln
python evaluate.py --runs runs_ln --ext-real external_data/real --ext-fake external_data/fake
python stats.py --results results.csv --runs runs_ln
```

`python run_all.py` without `--head-norm` reproduces the original head, whose tanh units saturate
(Section 3 of the paper). Finished runs are skipped, so every command can be stopped and restarted.

**Study 2 (FQ-Det)**:

```
python gen_fakes.py                 # fake sets of the four generator families
cd fqdet
python check_heads.py               # circuit == PennyLane, parameter counts match
python extract.py --size 128        # frozen CLIP + DINOv2 features
powershell -File run_chain.ps1      # every pre-registered run in order
python stats_fqdet.py               # statistics, tables and figures
```

On Linux or macOS, run the `python run.py ...` lines listed in `run_chain.ps1` one by one.

**Exploratory analyses** (after Study 1 and the FQ-Det feature extraction):

```
python pooled.py gen                # fakes for the pooled control
python pooled.py train
python pooled.py eval
python pooled_stats.py
cd fqdet
python exploratory.py --exp main lp lowdata lrcheck   # reuses the data selection and seeds of run.py
python gen_quality.py
python stats_exploratory.py         # writes report_exploratory.md and figures/exploratory_lowdata.png
```

`exploratory.py` re-runs the 80 pre-registered Q and C configurations of the main setting as part of the
`main` experiment; they reproduce the pre-registered AUCs exactly. `--tag` and `--k` let several processes run
in parallel (results are merged by `stats_exploratory.py`).

## Not included

Model weights, generated images and cached features are not included because of their size (about 11 GB).
They are available from the authors on request.

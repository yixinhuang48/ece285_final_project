# Diffusion timestep importance for extreme solar ramps (ECE 285)

Savva Bogdanov, Yixin Huang, Ziteng Wang

This repo contains the baseline: data pipeline, 1-D diffusion model, DDPM and DDIM samplers, ramp metrics, uniform-schedule results and the final comparison script. The ablation and ramp-aware schedule are not implemented yet. See [docs/WORK_SPLIT.md](docs/WORK_SPLIT.md) for who does what and how.

## Final results

The report is [report/report.pdf](report/report.pdf). Ablation and schedule results are in [results/ablation](results/ablation/README.md), and the trajectory analysis is in [results/trajectory](results/trajectory/README.md).

## Setup

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

The data is not in the repo. Download it from [Kaggle](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data) (needs your own `~/.kaggle/kaggle.json`):

```bash
for p in 1 2; do kaggle datasets download anikannal/solar-power-generation-data -f Plant_${p}_Generation_Data.csv -p data; done
```

```bash
for z in data/*.zip; do unzip -n "$z" -d data/raw; done
```

## Run

```bash
python -m unittest discover tests
```

```bash
python -m scripts.evaluate
```

`evaluate` uses the committed checkpoint and overwrites the files in `results/`. On an Apple M5 (MPS) it takes roughly 12 minutes or more, mostly in the 1000-step samplers. Add `--steps 5 10 20 25 50 100` to skip 1000-step DDIM.

To reproduce the other artifacts (the first command **overwrites** the shared checkpoint):

```bash
python -m scripts.train
```

```bash
python -m scripts.train --drop-outages --out checkpoints/no_outages.pt --log results/no_outages/train_log.json
```

```bash
python -m scripts.evaluate --ckpt checkpoints/no_outages.pt --out results/no_outages
```

```bash
python -m scripts.clip_check
```

```bash
python -m scripts.clip_check --ckpt checkpoints/no_outages.pt --out results/no_outages/clip_check.csv --steps 5 10 20 25 50 100
```

```bash
python -m scripts.clip_check --ckpt checkpoints/no_outages.pt --out results/no_outages/clip_check_1000.csv --steps 1000
```

Retraining on different hardware or library versions may not give identical weights.

## Setup choices

| Item | Choice |
|---|---|
| Windows | 1026 complete inverter-days (Plant 1: 430, Plant 2: 596), AC power |
| Normalization | `x = 2P/C - 1`, C = the inverter's maximum training output. A ramp of 1.0 is 50% of capacity |
| Split by calendar day | train to 06-07 (608 windows, 21 days), val 06-08 to 06-12 (220, 5 days), test 06-13 to 06-17 (198, 5 days) |
| Daytime set I | clock indices with mean training P/C above 0.01: indices 25-73 |
| Model | 10 residual 1-D conv blocks, 64 channels, dilations 1-16, 497k parameters, plus sin/cos clock-time input channels |
| Training | AdamW, lr 1e-3 with cosine decay over 5000 steps, batch 128, EMA, seed 0 |
| Checkpoint | lowest validation noise-prediction loss, checked every 250 steps: step 500 |
| Sampling | 2048 windows per run, 3 noise seeds |

The split dates, daytime threshold, clock channels and training settings are not fixed by the report, so the final write-up should state them.

## Chosen setup results

Test days, mean over 3 seeds, windows removed, clipped DDIM (DDPM unclipped). Full tables: [results/chosen/](results/chosen/baseline_table.md).

| Method | Steps | D_ramp raw | D_ramp anomalous | p95 error | p99 error | Power W1 | ACF error |
|---|---|---|---|---|---|---|---|
| DDPM | 1000 | 0.050 | 0.046 | 0.033 | 0.050 | 0.064 | 0.025 |
| DDIM | 5 | 0.262 | 0.276 | 0.279 | 0.279 | 0.068 | 0.044 |
| DDIM | 10 | 0.152 | 0.167 | 0.182 | 0.145 | 0.068 | 0.035 |
| DDIM | 20 | 0.082 | 0.095 | 0.106 | 0.032 | 0.069 | 0.029 |
| DDIM | 25 | 0.062 | 0.075 | 0.078 | 0.011 | 0.071 | 0.026 |
| DDIM | 50 | 0.065 | 0.057 | 0.031 | 0.077 | 0.069 | 0.022 |
| DDIM | 100 | 0.078 | 0.065 | 0.012 | 0.103 | 0.070 | 0.021 |
| DDIM | 1000 | 0.105 | 0.091 | 0.013 | 0.135 | 0.070 | 0.019 |
| Real val days | | 0.075 | 0.092 | 0.094 | 0.051 | 0.010 | 0.024 |
| Gaussian fit | | 0.015 | 0.034 | 0.006 | 0.005 | 0.060 | 0.022 |

Settings differ from the original setup below in: 808 windows (Plant 1: 424, Plant 2: 384), split 451 / 190 / 167, and a checkpoint selected at step 250, the first check, so the best point may be earlier.

Within-day metrics and day-level intervals are in [results/chosen/diagnostics.csv](results/chosen/diagnostics.csv). The main caution: 25-step DDIM scores well on pooled `D_ramp`, yet 40% of its windows have no large ramp against 11% of real test days. The Gaussian baseline beats the listed diffusion samplers on the within-day ramp metrics too.

```bash
python -m scripts.evaluate --ckpt checkpoints/no_outages.pt --clip --out results/chosen
```

```bash
python -m scripts.diagnostics
```

## Baseline results

`D_ramp` is the tail Wasserstein-1 distance of eq. (3), lower is better. Values are scored against **test** days, mean over 3 seeds. Full tables with standard deviations and validation scores are in [results/baseline_table.md](results/baseline_table.md).

| Method | Steps | D_ramp raw | D_ramp anomalous | p95 error | p99 error | Power W1 | ACF error |
|---|---|---|---|---|---|---|---|
| DDPM | 1000 | 0.101 | 0.097 | 0.019 | 0.168 | 0.053 | 0.023 |
| DDIM | 5 | 0.255 | 0.258 | 0.256 | 0.087 | 0.078 | 0.011 |
| DDIM | 10 | 0.142 | 0.145 | 0.174 | 0.041 | 0.064 | 0.016 |
| DDIM | 20 | 0.090 | 0.090 | 0.099 | 0.079 | 0.058 | 0.017 |
| DDIM | 25 | 0.089 | 0.086 | 0.079 | 0.108 | 0.059 | 0.017 |
| DDIM | 50 | 0.110 | 0.104 | 0.028 | 0.178 | 0.059 | 0.018 |
| DDIM | 100 | 0.137 | 0.131 | 0.003 | 0.215 | 0.058 | 0.020 |
| DDIM | 1000 | 0.165 | 0.158 | 0.025 | 0.244 | 0.059 | 0.022 |
| Real val days | | 0.059 | 0.066 | 0.082 | 0.012 | 0.007 | 0.010 |
| Real train days | | 0.149 | 0.132 | 0.031 | 0.244 | 0.049 | 0.025 |
| Gaussian fit to train | | 0.010 | 0.021 | 0.001 | 0.014 | 0.046 | 0.025 |

![Ramp tail](results/figures/ramp_ccdf.png)
![D_ramp against steps](results/figures/dramp_vs_steps.png)
![Real and generated days](results/figures/samples.png)

## Read this before running ablations

**1. The pre-ablation check of Sec. 2.2 fails.** Full DDPM has raw `D_ramp` 0.101 on test, while real validation days score 0.059 against test (anomalous: 0.097 against 0.066). See [results/checks.json](results/checks.json). The bootstrap intervals there resample windows, not days, so they are too narrow.

**2. The splits have different ramp tails.** The p99 raw ramp is 1.08 in training, 0.82 in validation and 0.84 in test. DDIM with 1000 steps has p99 1.08 and `D_ramp` 0.018 against **training** days, so its raw ramp tail closely matches the one it learned. Fewer uniform steps thin the generated tail, which moves it towards the calmer later days. On validation `D_ramp` is lowest at 20 steps, and on test at 20-25. A positive or negative `I(B)` can therefore reflect tail thinning that happens to offset this shift, not better fidelity.

**3. Plant 2 has long zero-power stretches in daytime.** A window is flagged if power is exactly 0 for at least one hour between 08:00 and 16:00. This covers 212 of Plant 2's windows and 6 of Plant 1's, and 25.8% / 13.6% / 15.7% of train / val / test. They look like outages or curtailment, but the dataset does not say. They create large on/off ramps. The report only drops missing records, so the main baseline keeps them.

A separate model trained and scored without them ([results/no_outages/](results/no_outages/baseline_table.md)):

| Raw D_ramp on test | With them | Without them |
|---|---|---|
| DDPM 1000 | 0.101 | 0.050 |
| Real val days | 0.059 | 0.075 |
| DDIM 20 | 0.090 | 0.293 |
| DDIM 1000 | 0.165 | 0.329 |

DDPM passes the check without them. DDIM gets much worse, and diverges more often (point 4). The two columns use different windows and different models, so this does not isolate a single cause. That model's checkpoint was also chosen by its own validation loss.

**4. Unclipped DDIM sometimes diverges.** Valid windows lie roughly in [-1, 1.13]. With the main checkpoint, 1.4-5.7% of uniform DDIM windows have some value outside [-1.5, 1.5], and the largest absolute value is about 19. Without zero-power windows it is about 7-14%. DDPM had none with either model. A possible cause is that errors at high noise are amplified (ς_T is about 157), but this has not been tested.

Clipping x̂0 to [-1, 1] and recomputing ε (`clip_x0=(-1, 1)` in `ddim_sample`) removed all of these on the main checkpoint ([results/clip_check.csv](results/clip_check.csv)):

| Steps | Test D_ramp raw, no clip | Test D_ramp raw, clip | p99 no clip | p99 clip |
|---|---|---|---|---|
| 5 | 0.255 | 0.326 | 0.750 | 0.488 |
| 10 | 0.142 | 0.156 | 0.796 | 0.706 |
| 20 | 0.089 | 0.083 | 0.915 | 0.867 |
| 25 | 0.089 | 0.075 | 0.945 | 0.898 |
| 50 | 0.110 | 0.084 | 1.014 | 0.971 |
| 100 | 0.137 | 0.103 | 1.051 | 1.009 |
| 1000 | 0.165 | 0.130 | 1.081 | 1.041 |

With clipping, fewer steps still thin the tail, so the effect in point 2 remains. Clipping departs from eq. (4), so using it is a team decision and the report must say so. Proposition 3's identity is algebraic and still holds if `g_k` is the recomputed ε. Clipping also changes the denoiser, which matters when interpreting Proposition 2.

### All four setups

Raw `D_ramp` of uniform DDIM against **test** days, mean over 3 seeds:

| Steps | Keep windows, no clip | Keep windows, clip | Remove windows, no clip | Remove windows, clip |
|---|---|---|---|---|
| 5 | 0.255 | 0.326 | 0.723 | 0.262 |
| 10 | 0.142 | 0.156 | 0.390 | 0.152 |
| 20 | 0.090 | 0.083 | 0.293 | 0.082 |
| 25 | 0.089 | 0.075 | 0.326 | 0.062 |
| 50 | 0.110 | 0.084 | 0.336 | 0.065 |
| 100 | 0.137 | 0.103 | 0.326 | 0.078 |
| 1000 | 0.165 | 0.130 | 0.329 | 0.105 |
| Real val days | 0.059 | 0.059 | 0.075 | 0.075 |

The same against **validation** days, which is what choices should be based on:

| Steps | Keep windows, no clip | Keep windows, clip | Remove windows, no clip | Remove windows, clip |
|---|---|---|---|---|
| 5 | 0.204 | 0.317 | 0.754 | 0.225 |
| 10 | 0.098 | 0.143 | 0.419 | 0.107 |
| 20 | 0.042 | 0.032 | 0.329 | 0.019 |
| 25 | 0.052 | 0.026 | 0.362 | 0.032 |
| 50 | 0.113 | 0.076 | 0.373 | 0.090 |
| 100 | 0.146 | 0.110 | 0.363 | 0.113 |
| 1000 | 0.173 | 0.139 | 0.365 | 0.142 |

- "Keep" and "remove" use different models and different validation and test windows, so compare across them with caution. Clip against no clip within one model is a direct comparison.
- Clipping removed every out-of-range window in both models. Without clipping, the no-outage model had 7-14%.
- With windows removed and clipping on, `D_ramp` against training days falls steadily as steps increase, to 0.037 at 100 steps and 0.014 at 1000 ([clip_check.csv](results/no_outages/clip_check.csv), [clip_check_1000.csv](results/no_outages/clip_check_1000.csv)). On validation and test it is lowest at 20-50 steps, because the training tail is still heavier (p99 0.97, against 0.78 on validation and 0.83 on test).

**Chosen setup** (see [the work split](docs/WORK_SPLIT.md#setup-decision)): remove the zero-power windows, clip, and keep the report's 50-step base schedule. The reasons are that full DDPM passes the pre-ablation check only without those windows, and that clipping stops the divergence. Validation `D_ramp` alone does not settle it: at 50 steps, keeping the windows with clipping scores lower (0.076 against 0.090), on a different set of days. Savva and Ziteng still need to confirm it, and the report must state both changes.

**5. Pooled `D_ramp` is not enough on its own.** A multivariate Gaussian fitted to training windows scores much better on test than the diffusion model, even better than real validation days. `D_ramp` pools ramps over all times and ignores how they are arranged within a day. Always show it with the other metrics and sample plots.

**6. The data is small.** Training covers 21 days, and inverters on the same day see the same weather. Validation loss is lowest at step 500 and rises afterwards. In an earlier 20,000-step run it went from 0.044 at step 1,000 to 0.080 ([log](results/train_log_20k.json)). The median distance from a DDPM sample to its nearest training window (0.178) is similar to that of real validation windows (0.171), and no sample is a near copy (RMSE below 0.01). This does not rule out subtler memorization. Checkpoints were not compared by sample quality.

Generated night-time values also jitter slightly around zero power, including slightly negative power.

## Setup decision

1. Remove the zero-power windows and use `checkpoints/no_outages.pt`.
2. Clip x̂0 to [-1, 1] in DDIM.
3. Choose schedules with `I(B)` on validation days, and also report `I(B)` against training days.

The "Baseline results" table is for the original setup (windows kept, no clipping). Details and limits are in [the work split](docs/WORK_SPLIT.md#setup-decision).

## Layout

```
src/                  data.py, model.py, diffusion.py, metrics.py
scripts/              train.py, evaluate.py, clip_check.py, final_eval.py, diagnostics.py
tests/                sampler and metric checks, including the Prop. 3 identity
checkpoints/          no_outages.pt (shared), baseline.pt (original setup)
results/              tables, figures, checks, training logs
docs/WORK_SPLIT.md
report/               NeurIPS-style report (report.tex, report.pdf)
```

# Work split (3 people)

This is a proposal. Yixin has the starter work (part A), which is built. The remaining parts are split between Savva and Ziteng. Which of them takes which is arbitrary, so swap if you prefer.

| Part | Owner | Report sections | Delivers |
|---|---|---|---|
| A. Starter: data and baseline | Yixin | 2.1, 2.2 | baseline and outage/clipping study (done) |
| B. Denoising-trajectory analysis | Savva | Props. 1 and 2 | how the ramp tail emerges over diffusion time |
| C. Ablation and ramp-aware schedule | Ziteng | Props. 3 and 4, Algorithm 1 | `I(B)`, ramp-aware schedules |
| D. Final comparison and report assembly | Savva | "Evaluation" in 2.3 | uniform vs ramp-aware test comparison, merged report |

B and C can both start now from `checkpoints/no_outages.pt`. Only the final comparison (D) waits for C.

## Setup decision

Savva and Ziteng: please confirm this before producing final numbers.

| Choice | Decision |
|---|---|
| Zero-power windows | Remove them: `build_dataset(drop_outages=True)` |
| Shared checkpoint | `checkpoints/no_outages.pt` |
| Sampling | Clip x̂0: `ddim_sample(..., clip_x0=(-1, 1))` |
| Base schedule | `uniform_schedule(50)` |
| Timestep importance | `I(B)` on validation days chooses the schedule. Also report `I(B)` against training days |

Why, with the numbers in the [four-setup comparison](../README.md#all-four-setups):
- Full DDPM passes the report's pre-ablation check without the windows (raw test `D_ramp` 0.050 against 0.075 for real validation days) and fails it with them (0.101 against 0.059). DDPM here is not clipped.
- Clipping removed every out-of-range window. Without it, about 7% or more of DDIM windows diverge once the windows are removed.
- At 50 steps this setup scores 0.065 on test and 0.090 on validation.

Limits to state in the report:
- Removing the windows and clipping both depart from the written method.
- Validation alone does not pick this setup: keeping the windows with clipping scores 0.076 at 50 steps, on a different set of days.
- With 5 validation and 5 test days, differences may not hold when whole days are resampled.
- The zero-power stretches look like outages or curtailment, but the dataset does not confirm it.
- The training tail is still heavier than the validation and test tails, so fewer steps can look better only because they thin the tail.

## Report sections

The report is [report/report.tex](../report/report.tex) in the NeurIPS preprint style ([compiled PDF](../report/report.pdf)). The midterm text and the baseline results are already filled in. Red `TODO` notes mark what is missing.

| Report section | Writer | Status |
|---|---|---|
| Abstract, 1 Introduction, 2 Related Work and Novelty | Yixin | drafted; Savva adds the final results sentence to the abstract with Ziteng |
| 3.1 Data, 3.2 Model and sampling | Yixin | drafted |
| 3.3 Importance and schedules, Propositions 3 and 4 | Ziteng | midterm text in place; check it against your implementation |
| Propositions 1 and 2 | Savva | midterm text in place; check it against your analysis |
| 4.1 Setup, 4.2 Baseline results | Yixin | drafted |
| 4.3 Denoising trajectory analysis | Savva | drafted; comparison with `I(B)` waits for 4.4 |
| 4.4 Timestep ablation | Ziteng | **to write** |
| 4.5 Schedules: construction | Ziteng | **to write** |
| 4.5 Schedules: final comparison | Savva | **to write** |
| 5 Limitations | all | drafted; add yours |
| 6 Conclusion | Savva | **to write** |
| Author contributions | each | add your own |

The midterm feedback asked to clarify the novelty and add more comprehensive evaluation and insightful analysis. In your sections: say how your result differs from what DDIM or schedule optimization already shows, report seed spread and day-level intervals, report more than one metric (see Table 5 in the report), and explain *why* a result happens, including null results.

Compile with `cd report && tectonic report.tex`, or upload the `report/` folder to Overleaf.

## Rules for everyone

1. **Use the committed checkpoint.** Do not retrain or overwrite `checkpoints/no_outages.pt` unless all three agree, because every number depends on it.
2. **Do not tune on test days.** Make every choice on validation days. Test days are for final reporting. The baseline tables already show test numbers, so do not pick settings from them.
3. **Share `src/`.** Use `ramps`, `tail_w1`, `cvar`, `ddim_sample` and `initial_noise` as they are. If you need to change one, open a PR and tell the others.
4. **Seeds.** Baseline tables use noise seeds 0-2. Use 100-109 for ablation, 200-209 for choosing λ, and 300-309 for the final test comparison.
5. **Git.** Work on your own branch (`trajectory`, `ablation`, `evaluation` for D), keep your code in your own script and `results/` subfolder, and merge through a PR that one teammate has read.
6. **Before pushing,** run `python -m unittest discover tests`. Never commit `data/` or `kaggle.json`.

First-time setup is in the [README](../README.md). A GPU is not required for B or C. The baseline was run on an Apple M5 using MPS.

### The sampler interface

```python
from src.data import build_dataset
from src.diffusion import (ddim_sample, get_device, initial_noise, load_checkpoint,
                           remove_steps, uniform_schedule)
from src.metrics import cvar, ramps, tail_w1

device = get_device()
ds = build_dataset(drop_outages=True)
model = load_checkpoint("checkpoints/no_outages.pt", device)

x_T = initial_noise(2048, seed=100)
tau = uniform_schedule(50)
gen = ddim_sample(model, x_T, tau, device, clip_x0=(-1, 1)).numpy()
d = tail_w1(ramps(gen, ds.daytime), ramps(ds.x["val"], ds.daytime))
```

- Windows are normalized as `x = 2P/C - 1`, so a ramp of 1.0 equals 50% of the inverter's capacity.
- `ramps(x, ds.daytime)` gives raw ramps. `ramps(x, ds.daytime, ds.mean_increment)` gives anomalous ramps. Report both.
- `tau` is `[0, ..., 1000]`. `tau[k]` is the report's τ_k.
- `callback(k, t, x_t, eps, x0_hat, batch_start)` runs before each DDIM update. The tensors are on the model's device, so call `.cpu()` before storing them.

## A. Starter: data and baseline (Yixin)

**Done:** preprocessing, chronological split, model, training, DDPM and DDIM samplers, metrics, uniform-schedule baseline, the full-DDPM check, and the zero-power-window and clipping study ([results](../results/)).

**Handover:**
1. Walk Savva and Ziteng through the baseline, the findings in the README and the setup decision above.
2. Review the drafted report sections listed above for your part.

## B. Denoising-trajectory analysis (Savva)

**Goal:** show at which noise levels the extreme-ramp content of the denoised estimate x̂0 appears.

1. Create `scripts/trajectory.py`. Run `ddim_sample` with `clip_x0=(-1, 1)`, `uniform_schedule(1000)` and a callback that stores `x0_hat` about every 10 steps. Use 2048 samples from at least 3 seeds.
2. At each stored t, compute p95, p99, CVaR95 and CVaR99 of `ramps(x0_hat, ...)`, both raw and anomalous.
3. Plot each statistic against t, and also against ς_t on a log axis (`SIGMA[t]` in `src/diffusion.py`). Draw the real validation values as horizontal lines.
4. **Proposition 2:** with an exact denoiser, CVaR does not decrease as t goes down to 0. Report every place the learned trajectory violates this by more than the seed-to-seed spread. A violation points to model or discretization error. Quantiles are allowed to be non-monotone.
5. **Proposition 1:** take r as the real validation p95 and p99 ramps, find where ς_t = r/√2, and mark it on the plots. Later, compare this region with C's `I(B)`. It is a hypothesis to test, so report disagreement as it is.
6. Repeat with `uniform_schedule(50)`, the base schedule C uses.
7. **Time of day:** for generated and real windows, plot a histogram of the clock index of the top-5% ramps, raw and anomalous. This covers the sunrise and sunset concern in Sec. 1.7. `ramps` returns a flattened array, so reshape it to `(-1, len(ds.daytime))`.

**Done when:** you have trajectory figures with error bands, the time-of-day figure, and a short write-up in `results/trajectory/README.md`.

## C. Ablation and ramp-aware schedule (Ziteng)

**Goal:** measure `I(B)` and build schedules for S in {5, 10, 20, 25}.

1. Create `scripts/ablation.py`. The base schedule is `tau0 = uniform_schedule(50)`. Positions 0 and 50 cannot be removed, so split positions 1-49 into about 10 contiguous blocks of about 5.
2. For each of the 10 noise seeds (100-109), compute `D_ramp` for the base run and for `remove_steps(tau0, B)` using the **same** `x_T`. Then `I(B) = D(without B) - D(base)` on validation days.
3. Report the mean and standard deviation of `I(B)` over seeds for raw and anomalous ramps. Before running, agree with the team which one builds the schedule. If most `|I(B)|` are no bigger than their spread, say so. Then increase N or use larger blocks.
4. **Proposition 3 predictor:** in one base run, save `eps` at every step with the callback. For each removable k, compute `|SIGMA[tau[k-1]] - SIGMA[tau[k]]| * norm(g_k - g_{k+1})`. Sum or average it over each block and report its Spearman correlation with `|I(B)|`. Also ablate single steps to check them against the second-order claim. The bound is local and ignores later steps, so a weak correlation is a valid result.
5. **Algorithm 1:** build `p_B`, then a piecewise-linear CDF F over (0, 1000], then `tau_k = ceil(F_inverse(k/S))`. Give each block a contiguous timestep interval, with the intervals together covering (0, 1000]. Write down where you put the boundaries.
6. The report does not cover two edge cases, so handle them and test both:
   - Force `tau_0 = 0` and `tau_S = 1000`. If λ = 1 and the last block has zero mass, the formula gives `tau_S < 1000`, which the sampler rejects.
   - `ceil` can produce repeated timesteps when mass is concentrated. Resolve duplicates so there are exactly S strictly increasing steps.
7. Check that λ = 0 reproduces `uniform_schedule(S)` for every budget.
8. Choose λ from {0, 0.25, 0.5, 0.75, 1} separately for each S, by mean validation `D_ramp` over seeds 200-209.
9. Save each result as `results/schedules/ramp_aware_S{S}.json`:

```json
{"S": 10, "lambda": 0.5, "ramp_type": "raw", "tau": [0, 100, 1000], "blocks": [[1, 2, 3, 4, 5]], "importance": [0.0]}
```

(`tau` is shortened here. It must have S + 1 entries.)

10. **Add a control schedule.** In the dry run, a hand-picked schedule that simply puts more steps at low noise, `[0,25,60,110,180,270,380,510,660,820,1000]`, scored raw validation `D_ramp` 0.035 against 0.107 for uniform at S = 10 (no-outage model, clipped). It used no importance values. So beating uniform does not show that `I(B)` helped. Compare the ramp-aware schedule with a fixed nonuniform schedule like this one too. `final_eval` compares each file with uniform, so the control can be a second file per budget (same `S` and `tau` fields, different file name). Put controls in `results/schedules/` and say which file is which. For a direct ramp-aware vs control interval, call `paired_bootstrap` on the two.

**Done when:** you have an `I(B)` bar chart with error bars, the Proposition 3 scatter plot, and four schedule files. If λ = 0 wins, report that.

## D. Final comparison and report assembly (Savva)

The script, `scripts/final_eval.py`, is already written. It was dry-run on validation days with placeholder schedules only, so there are no ramp-aware results yet.

1. When C's files are in `results/schedules/`, check them on validation, then run the test comparison once. Keep both `--ckpt` and `--clip`; the script's defaults are the old setup:

```bash
python -m scripts.final_eval --split val --ckpt checkpoints/no_outages.pt --clip
```

```bash
python -m scripts.final_eval --split test --ckpt checkpoints/no_outages.pt --clip
```

2. It writes `table.md`, `summary.csv`, `per_seed.csv` and `differences.json` to `results/final_<split>/`. For every file in the schedule folder it runs uniform and that schedule with the same noise (seeds 300-309) and reports paired bootstrap intervals for the `D_ramp` difference, resampling real windows and, separately, whole real days. Generated windows are resampled as windows in both.
3. **Expect wide day-level intervals.** There are only 5 validation and 5 test days. In the dry run (S = 10, validation, no-outage model, clipped, 200 replicates), a raw `D_ramp` difference of 0.072 had a window-level interval of [0.015, 0.115] and a day-level interval of [-0.137, 0.136]. Report both, and do not claim a day-level win that the interval does not support.
4. Write your report sections listed above and merge everyone's into `report/report.tex`.

**Done when:** one table compares uniform and ramp-aware at every budget, with intervals, and one script reproduces it.

## Suggested order

| Step | Yixin | Savva | Ziteng |
|---|---|---|---|
| 1 | Hand over the baseline, all confirm the setup | Setup, DDIM-1000 trajectories | Setup, block ablation |
| 2 | Review the drafted report sections | CVaR and quantile analysis, Prop. 1 overlay, time of day | Prop. 3 predictor, Algorithm 1, λ selection |
| 3 | Review teammates' PRs | Run the final comparison, compare Prop. 1 with `I(B)` | Hand schedules to Savva, write up |
| 4 | Everyone: figures and slides | Merge the report | |

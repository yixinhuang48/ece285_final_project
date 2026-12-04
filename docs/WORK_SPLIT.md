# Work split (3 people)

This is a proposal. Yixin is listed with the baseline and evaluation part. The assignment of Savva and Ziteng to B and C is arbitrary, so swap if you prefer.

| Part | Owner | Report sections | Delivers |
|---|---|---|---|
| A. Data, baseline, final evaluation | Yixin | 2.1, 2.2, "Evaluation" in 2.3 | baseline (done), outage study, uniform vs ramp-aware test comparison |
| B. Denoising-trajectory analysis | Savva | Props. 1 and 2 | how the ramp tail emerges over diffusion time |
| C. Ablation and ramp-aware schedule | Ziteng | Props. 3 and 4, Algorithm 1 | `I(B)`, ramp-aware schedules |

B and C can both start now from `checkpoints/baseline.pt`. Only A's final comparison waits for C.

## Settle these first (all three)

The baseline [fails the report's pre-ablation check](../README.md#read-this-before-running-ablations). B and C can write and test code now, but should not produce final numbers until the team decides:

1. **Zero-power windows:** keep or drop the Plant 2 ones. Dropping them means switching to `checkpoints/no_outages.pt` and `build_dataset(drop_outages=True)`.
2. **Clipping:** keep unclipped DDIM (eq. 4) or pass `clip_x0=(-1, 1)` to `ddim_sample`. With `baseline.pt`, at least 1.4% of unclipped uniform DDIM windows diverge (7% or more with `no_outages.pt`), which can distort a top-5% metric. Clipping removed this in both models. The [four-setup comparison](../README.md#all-four-setups) suggests dropping the windows **and** clipping, with the 50-step base schedule.
3. **Reading `I(B)`:** the training tail is heavier than the validation and test tails. Fewer steps thin the generated tail, so a schedule can score better on validation without being closer to the learned distribution. Consider also reporting `I(B)` against training days.

Rerun the pre-ablation check for whatever setup you choose, and report the answer even if it still fails.

## Rules for everyone

1. **Use the committed checkpoint.** Do not retrain or overwrite `checkpoints/baseline.pt` unless all three agree, because every number depends on it.
2. **Do not tune on test days.** Make every choice on validation days. Test days are for final reporting. The baseline tables already show test numbers, so do not pick settings from them.
3. **Share `src/`.** Use `ramps`, `tail_w1`, `cvar`, `ddim_sample` and `initial_noise` as they are. If you need to change one, open a PR and tell the others.
4. **Seeds.** Baseline tables use noise seeds 0-2. Use 100-109 for ablation, 200-209 for choosing λ, and 300-309 for the final test comparison.
5. **Git.** Work on your own branch (`trajectory`, `ablation`, `evaluation`), keep your code in your own script and `results/` subfolder, and merge through a PR that one teammate has read.
6. **Before pushing,** run `python -m unittest discover tests`. Never commit `data/` or `kaggle.json`.

First-time setup is in the [README](../README.md). A GPU is not required for B or C. The baseline was run on an Apple M5 using MPS.

### The sampler interface

```python
from src.data import build_dataset
from src.diffusion import (ddim_sample, get_device, initial_noise, load_checkpoint,
                           remove_steps, uniform_schedule)
from src.metrics import cvar, ramps, tail_w1

device = get_device()
ds = build_dataset()
model = load_checkpoint("checkpoints/baseline.pt", device)

x_T = initial_noise(2048, seed=100)
tau = uniform_schedule(50)
gen = ddim_sample(model, x_T, tau, device).numpy()
d = tail_w1(ramps(gen, ds.daytime), ramps(ds.x["val"], ds.daytime))
```

- Windows are normalized as `x = 2P/C - 1`, so a ramp of 1.0 equals 50% of the inverter's capacity.
- `ramps(x, ds.daytime)` gives raw ramps. `ramps(x, ds.daytime, ds.mean_increment)` gives anomalous ramps. Report both.
- `tau` is `[0, ..., 1000]`. `tau[k]` is the report's τ_k.
- `callback(k, t, x_t, eps, x0_hat, batch_start)` runs before each DDIM update. The tensors are on the model's device, so call `.cpu()` before storing them.

## A. Data, baseline and final evaluation (Yixin)

**Done:** preprocessing, chronological split, model, training, DDPM and DDIM samplers, metrics, uniform-schedule baseline, and the full-DDPM check ([results](../results/)).

**To do:**
1. Share the baseline results, including the findings in the README, with the team. Agree on whether the main experiments keep or drop the Plant 2 zero-power windows *before* B and C produce final numbers.
2. Write `scripts/final_eval.py`:
   - Read C's schedules from `results/schedules/*.json`.
   - For each budget S, run uniform and ramp-aware with the **same** noise, seeds 300-309, scored on test days.
   - Report `D_ramp` (raw and anomalous), p95 and p99 errors, power W1, ACF error and the number of network evaluations. `evaluate()` already returns all of these except the last, which is S.
   - Add a paired bootstrap: draw one set of window indices and apply it to both methods' generated windows (they are paired by initial noise), draw real test windows once per replicate, and record the difference in `D_ramp`. Report the 95% interval of that difference.
   - Also resample whole test **days** as a check. Inverters share weather, so resampling windows alone makes the intervals too narrow.
3. Own the report's experimental setup and baseline sections, then merge B's and C's sections.

**Done when:** one table compares uniform and ramp-aware at every budget, with intervals, and one script reproduces it.

## B. Denoising-trajectory analysis (Savva)

**Goal:** show at which noise levels the extreme-ramp content of the denoised estimate x̂0 appears.

1. Create `scripts/trajectory.py`. Run `ddim_sample` with `uniform_schedule(1000)` and a callback that stores `x0_hat` about every 10 steps. Use 2048 samples from at least 3 seeds.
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

**Done when:** you have an `I(B)` bar chart with error bars, the Proposition 3 scatter plot, and four schedule files. If λ = 0 wins, report that.

## Suggested order

| Step | A | B | C |
|---|---|---|---|
| 1 | Review baseline, settle outage question | Setup, DDIM-1000 trajectories | Setup, block ablation |
| 2 | Build `final_eval.py`, test it with a placeholder schedule | CVaR and quantile analysis, Prop. 1 overlay | Prop. 3 predictor, Algorithm 1, λ selection |
| 3 | Run the final test comparison | Time-of-day analysis, compare with `I(B)` | Hand schedules to A, write up |
| 4 | Everyone: merge sections, figures, slides | | |

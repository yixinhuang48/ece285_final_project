# Denoising-Trajectory Analysis (Part B)

## Objective

Investigate how extreme solar power ramps emerge during reverse diffusion, evaluate the empirical predictions of Propositions 1 and 2, and examine the sensitivity of ramp statistics to sampling resolution.

## Experimental setup

| Parameter | Value |
|---|---|
| Checkpoint | `checkpoints/no_outages.pt` |
| Dataset | Suspected outage windows removed |
| Reference distribution | Real validation windows |
| Validation windows | 190 |
| Window length | 96 measurements |
| Temporal resolution | 15 minutes |
| Diffusion timesteps | 1000 |
| Sampling schedules | Uniform DDIM-50 and DDIM-1000 |
| Generated windows per seed | 2048 |
| Random seeds | 0, 1, 2 |
| Total generated windows | 12,288 |
| Sampling batch size | 128 |
| Denoised estimate clipping | [-1, 1] |

The committed checkpoint is used without retraining. All comparisons are performed against validation data rather than test data.

Power is normalized as `x = 2P/C - 1`, where C is the inverter-specific maximum power observed in training. A raw normalized ramp magnitude of 1 corresponds to 50% of this capacity.

## Methodology

The sampler callback records the denoised estimate at approximately every tenth diffusion timestep, together with the last denoiser evaluation. The final generated windows are recorded at t = 0.

At each recorded timestep, the following statistics are calculated:

- 95th percentile (P95)
- 99th percentile (P99)
- CVaR95
- CVaR99

Both raw and anomalous ramps are evaluated using the shared `ramps()` and `cvar()` implementations in `src/metrics.py`.

Anomalous ramps subtract the expected time-dependent power increment estimated from the training dataset before taking the absolute magnitude.

Trajectory statistics are averaged across the three seeds. Shaded regions represent one sample standard deviation across seeds.

## Reproduction

Run the following commands from the repository root:

```bash
python -m scripts.trajectory
python -m scripts.analyze_trajectory
python -m scripts.plot_trajectory
python -m scripts.ramp_histograms
```

The first command performs diffusion sampling and saves the experimental results. The remaining commands operate on the saved results and do not require additional model inference. `ramp_histograms` reads the generated `.npy` windows, which are not committed, so run `trajectory` first on a fresh clone.

## Results

### Denoising trajectories

All eight ramp statistics exhibit non-monotonic, approximately U-shaped trajectories. Ramp magnitudes are initially large, decrease substantially at intermediate noise levels, and recover during late-stage denoising.

For DDIM-50, all eight seed-averaged statistics reach their recorded minima at t = 320. For DDIM-1000, the minima occur at t = 320 or t = 370.

| Statistic | Real validation | DDIM-50 final | DDIM-1000 final |
|---|---:|---:|---:|
| Raw P95 | 0.4715 | 0.5351 | 0.5789 |
| Raw P99 | 0.7758 | 0.9036 | 0.9620 |
| Raw CVaR95 | 0.6730 | 0.7633 | 0.8151 |
| Raw CVaR99 | 0.9906 | 1.1241 | 1.1856 |
| Anomalous P95 | 0.4825 | 0.5359 | 0.5783 |
| Anomalous P99 | 0.7631 | 0.9080 | 0.9636 |
| Anomalous CVaR95 | 0.6847 | 0.7662 | 0.8176 |
| Anomalous CVaR99 | 1.0220 | 1.1304 | 1.1915 |

| Summary | DDIM-50 | DDIM-1000 |
|---|---:|---:|
| Minimum timestep | 320 | 320–370 |
| Noise level at minimum | 1.364 | 1.364–1.748 |
| Suppression relative to real validation | 41.9–52.8% | 43.5–54.7% |
| Recovery relative to minimum | 94.5–135.4% | 110.7–164.7% |
| Final relative overestimation | 10.6–19.0% | 16.6–26.3% |

Suppression is calculated as 100 × (1 − minimum / real). Recovery is calculated as 100 × (final / minimum − 1).

Both sampling schedules overestimate all eight final ramp statistics. However, DDIM-50 is closer to the real validation values for every statistic considered.

The mean absolute differences between the two seed-averaged trajectories, evaluated at 51 shared recorded timesteps, range from 0.00486 to 0.01067 normalized ramp units.

These results indicate that the overall trajectory behavior persists despite a twentyfold reduction in sampling steps. They do not establish that DDIM-50 is superior under every evaluation metric.

### Proposition 1: Ramp-dependent noise thresholds

The theoretical noise threshold is calculated as:

`SIGMA[t] = r / sqrt(2)`

where r is the real validation P95 or P99 ramp magnitude. The nearest integer timestep is obtained using the noise schedule in `src/diffusion.py`.

| Ramp statistic | Real magnitude | Noise threshold | Nearest timestep |
|---|---:|---:|---:|
| Raw P95 | 0.47147 | 0.33338 | 98 |
| Raw P99 | 0.77583 | 0.54859 | 158 |
| Anomalous P95 | 0.48251 | 0.34119 | 101 |
| Anomalous P99 | 0.76312 | 0.53961 | 156 |

The predicted thresholds occur during the late-stage recovery of extreme ramp statistics, rather than near their intermediate minima.

The threshold locations are marked on all trajectory figures using dotted vertical lines.

**Pending:** Compare these predicted noise regions with the measured block importance I(B) from Part C. The trajectory observations alone do not establish causal timestep importance or confirm Proposition 1.

### Proposition 2: CVaR monotonicity

Proposition 2 predicts that CVaR does not decrease during reverse diffusion under the exact-denoiser assumptions.

For each pair of consecutive recorded timesteps, the CVaR difference is calculated separately for each seed, in the direction of decreasing diffusion timestep.

A transition is flagged when its mean change is negative and its magnitude exceeds one sample standard deviation of the paired seed differences. A numerical tolerance of 1e-6 is also applied.

This is a descriptive criterion for identifying decreases beyond seed-to-seed spread, not a formal statistical significance test.

| Metric | DDIM-50 violations | DDIM-1000 violations |
|---|---:|---:|
| Raw CVaR95 | 27/50 (54.0%) | 50/101 (49.5%) |
| Raw CVaR99 | 24/50 (48.0%) | 45/101 (44.6%) |
| Anomalous CVaR95 | 31/50 (62.0%) | 54/101 (53.5%) |
| Anomalous CVaR99 | 30/50 (60.0%) | 54/101 (53.5%) |

A total of 315 violations are identified across 604 metric-transition comparisons.

The observed decreases persist under both sampling resolutions. This suggests that coarse timestep discretization alone is unlikely to explain the non-monotonic behavior.

Learned denoiser error, finite-step discretization, clipping, and departures from the theoretical assumptions remain possible explanations. These empirical observations do not invalidate the proposition under its exact assumptions.

All flagged transitions are recorded in `prop2_violations.csv`.

### Time-of-day distribution

The largest 5% of daytime ramp magnitudes are selected independently for real validation data and each generated seed.

Their clock-time indices are recovered from the reshaped ramp arrays. Each histogram is normalized to sum to 100%, and generated histograms are averaged across seeds.

Both raw and anomalous generated ramp distributions reproduce the broad midday concentration observed in real validation data.

However, the generated distributions are smoother and more temporally dispersed. The real distributions exhibit sharper peaks of approximately 12–13% per 15-minute interval, whereas the generated distributions peak at approximately 5%.

Subtracting the expected daily increment does not substantially change the overall temporal concentration.

DDIM-50 and DDIM-1000 produce nearly identical time-of-day distributions, indicating limited sensitivity to sampling resolution for this particular comparison.

The sharper real-data peaks may partly reflect the limited number of validation days and correlations between inverter windows.

## Figures

### Raw ramp trajectories

![Raw ramp statistics versus timestep](figures/trajectory_raw_t.png)

![Raw ramp statistics versus noise level](figures/trajectory_raw_sigma.png)

### Anomalous ramp trajectories

![Anomalous ramp statistics versus timestep](figures/trajectory_anom_t.png)

![Anomalous ramp statistics versus noise level](figures/trajectory_anom_sigma.png)

### Time-of-day distributions

![Time-of-day distribution of extreme ramps](figures/ramp_histograms.png)

PDF versions of all figures are also provided for inclusion in the report.

## Output files

| File | Description |
|---|---|
| `real_validation.csv` | Reference ramp statistics |
| `trajectory_S{steps}_seed{seed}.csv` | Individual trajectory statistics |
| `generated_S{steps}_seed{seed}.npy` | Final generated windows |
| `trajectory_all.csv` | Combined trajectory statistics |
| `trajectory_summary.csv` | Seed means and standard deviations |
| `trajectory_analysis.csv` | Minima, suppression, recovery and final errors |
| `trajectory_agreement.csv` | Agreement between sampling schedules |
| `prop1_thresholds.csv` | Proposition 1 noise thresholds |
| `prop2_transitions.csv` | All recorded CVaR transitions |
| `prop2_violations.csv` | Flagged monotonicity violations |
| `prop2_summary.csv` | Proposition 2 violation summary |
| `ramp_histograms.csv` | Individual time-of-day histograms |
| `ramp_histograms_summary.csv` | Aggregated histogram statistics |
| `figures/` | PNG and PDF visualizations |

## Limitations

- The validation dataset contains only five distinct days. Inverter windows from the same day may be correlated.
- The training ramp distribution has a heavier tail than the validation and test distributions. Reduced sampling resolution may appear beneficial partly because it thins the generated tail.
- Removing suspected outage windows and clipping denoised estimates depart from the original theoretical method.
- Clipping can artificially inflate the concentration of early raw ramp magnitudes at the maximum possible value of 2.
- The dataset does not confirm whether the removed zero-power windows represent outages or curtailment.
- Only three noise seeds are used. Standard deviation bands describe seed variability and are not confidence intervals.
- Monotonicity violations are evaluated only at recorded timesteps. The two sampling schedules have different recording resolutions.
- Time-of-day histograms use dataset-specific top-5% thresholds and therefore compare timing rather than absolute exceedance probabilities.
- Nighttime ramps are excluded by the shared daytime mask.
- The observed trajectories describe the evolution of ramp statistics but do not directly measure the importance of individual sampling timesteps.

## Conclusion

Extreme ramp statistics undergo substantial intermediate suppression followed by late-stage recovery during reverse diffusion. This behavior is consistent across raw and anomalous ramps and persists under both DDIM-50 and DDIM-1000.

The Proposition 1 thresholds lie within the recovery region, while the learned CVaR trajectories exhibit numerous decreases beyond seed-to-seed variability, contrary to the monotonic direction predicted under Proposition 2's exact-denoiser assumptions.

These findings motivate the subsequent timestep ablation and ramp-aware schedule experiments. Whether the identified noise regions correspond to greater causal timestep importance remains to be evaluated using Part C.
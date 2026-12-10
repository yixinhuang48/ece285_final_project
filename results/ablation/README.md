# Timestep ablation and ramp-aware schedules

Checkpoint `checkpoints/no_outages.pt`, zero-power windows removed, clipped DDIM, 2048 windows per seed.

```bash
python -m scripts.ablation --stage predictor
python -m scripts.ablation --stage blocks
python -m scripts.ablation --stage single
python -m scripts.schedules
python -m scripts.final_eval --split test --ckpt checkpoints/no_outages.pt --clip
python -m scripts.aware_vs_control --split test
python -m scripts.plot_ablation
```

Fixed before any result: raw validation `I(B)` builds the schedule, and the control is `tau_k = round(1000 (k/S)^2)`.

| Steps | Uniform | Ramp-aware | Quadratic control |
|---|---|---|---|
| 5 | 0.263 | 0.100 | 0.120 |
| 10 | 0.151 | 0.072 | 0.065 |
| 20 | 0.081 | 0.081 | 0.067 |
| 25 | 0.062 | 0.062 | 0.063 |

Raw test `D_ramp`, seeds 300-309. At 20 and 25 steps validation chose λ = 0, so ramp-aware equals uniform.

- Timesteps 20-200 have the largest effect on validation days.
- `I(B)` changes sign between training and validation days in nine of ten blocks.
- Single-step effects do not add up to block effects.
- The Proposition 3 predictor ranks importance poorly (Spearman -0.12 for blocks, 0.27 for single steps).
- Most of the gain over uniform at 5 and 10 steps comes from placing steps at low noise.

Split: test. Checkpoint: checkpoints/no_outages.pt. Clipping: True. Mean over 10 noise seeds. Network evaluations per sample = steps.

| Schedule file | Steps | Schedule | Dramp_raw | Dramp_anom | p95_err_raw | p99_err_raw | p95_err_anom | p99_err_anom | power_w1 | acf_err | frac_out_of_range |
|---|---|---|---|---|---|---|---|---|---|---|---|
| control_S5.json | 5 | uniform | 0.2629 | 0.2762 | 0.2776 | 0.2811 | 0.2744 | 0.2950 | 0.0672 | 0.0435 | 0.0000 |
| control_S5.json | 5 | ramp_aware | 0.1198 | 0.1337 | 0.1545 | 0.0800 | 0.1517 | 0.0946 | 0.0644 | 0.0314 | 0.0000 |
| ramp_aware_S5.json | 5 | uniform | 0.2629 | 0.2762 | 0.2776 | 0.2811 | 0.2744 | 0.2950 | 0.0672 | 0.0435 | 0.0000 |
| ramp_aware_S5.json | 5 | ramp_aware | 0.0995 | 0.1127 | 0.1286 | 0.0422 | 0.1264 | 0.0581 | 0.0747 | 0.0309 | 0.0000 |
| control_S10.json | 10 | uniform | 0.1511 | 0.1658 | 0.1822 | 0.1460 | 0.1794 | 0.1590 | 0.0673 | 0.0343 | 0.0000 |
| control_S10.json | 10 | ramp_aware | 0.0652 | 0.0778 | 0.0814 | 0.0120 | 0.0804 | 0.0100 | 0.0752 | 0.0281 | 0.0000 |
| ramp_aware_S10.json | 10 | uniform | 0.1511 | 0.1658 | 0.1822 | 0.1460 | 0.1794 | 0.1590 | 0.0673 | 0.0343 | 0.0000 |
| ramp_aware_S10.json | 10 | ramp_aware | 0.0718 | 0.0849 | 0.0915 | 0.0120 | 0.0902 | 0.0235 | 0.0692 | 0.0286 | 0.0000 |
| control_S20.json | 20 | uniform | 0.0808 | 0.0942 | 0.1070 | 0.0278 | 0.1054 | 0.0416 | 0.0686 | 0.0283 | 0.0000 |
| control_S20.json | 20 | ramp_aware | 0.0674 | 0.0571 | 0.0230 | 0.0877 | 0.0226 | 0.0744 | 0.0705 | 0.0220 | 0.0000 |
| ramp_aware_S20.json | 20 | uniform | 0.0808 | 0.0942 | 0.1070 | 0.0278 | 0.1054 | 0.0416 | 0.0686 | 0.0283 | 0.0000 |
| ramp_aware_S20.json | 20 | ramp_aware | 0.0808 | 0.0942 | 0.1070 | 0.0278 | 0.1054 | 0.0416 | 0.0686 | 0.0283 | 0.0000 |
| control_S25.json | 25 | uniform | 0.0619 | 0.0738 | 0.0783 | 0.0156 | 0.0764 | 0.0083 | 0.0700 | 0.0255 | 0.0000 |
| control_S25.json | 25 | ramp_aware | 0.0632 | 0.0560 | 0.0335 | 0.0760 | 0.0330 | 0.0620 | 0.0701 | 0.0226 | 0.0000 |
| ramp_aware_S25.json | 25 | uniform | 0.0619 | 0.0738 | 0.0783 | 0.0156 | 0.0764 | 0.0083 | 0.0700 | 0.0255 | 0.0000 |
| ramp_aware_S25.json | 25 | ramp_aware | 0.0619 | 0.0738 | 0.0783 | 0.0156 | 0.0764 | 0.0083 | 0.0700 | 0.0255 | 0.0000 |

`D_ramp` difference, uniform minus ramp-aware (positive favours ramp-aware), on seeds pooled:

| Schedule file | Steps | Ramps | Difference | 95% CI, windows | 95% CI, days |
|---|---|---|---|---|---|
| control_S5.json | 5 | raw | 0.1430 | [0.1341, 0.1543] | [0.1307, 0.1515] |
| control_S5.json | 5 | anom | 0.1425 | [0.1352, 0.1507] | [0.1201, 0.1502] |
| ramp_aware_S5.json | 5 | raw | 0.1634 | [0.1531, 0.1758] | [0.1397, 0.1717] |
| ramp_aware_S5.json | 5 | anom | 0.1634 | [0.1552, 0.1728] | [0.1315, 0.1723] |
| control_S10.json | 10 | raw | 0.0860 | [0.0699, 0.0945] | [0.0391, 0.0928] |
| control_S10.json | 10 | anom | 0.0880 | [0.0811, 0.0955] | [0.0425, 0.0965] |
| ramp_aware_S10.json | 10 | raw | 0.0793 | [0.0702, 0.0869] | [0.0431, 0.0847] |
| ramp_aware_S10.json | 10 | anom | 0.0809 | [0.0757, 0.0875] | [0.0438, 0.0881] |
| control_S20.json | 20 | raw | 0.0136 | [-0.0179, 0.0402] | [-0.0411, 0.0507] |
| control_S20.json | 20 | anom | 0.0371 | [0.0018, 0.0521] | [-0.0482, 0.0556] |
| ramp_aware_S20.json | 20 | raw | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| ramp_aware_S20.json | 20 | anom | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| control_S25.json | 25 | raw | -0.0015 | [-0.0168, 0.0200] | [-0.0336, 0.0246] |
| control_S25.json | 25 | anom | 0.0180 | [-0.0062, 0.0251] | [-0.0418, 0.0270] |
| ramp_aware_S25.json | 25 | raw | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| ramp_aware_S25.json | 25 | anom | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |

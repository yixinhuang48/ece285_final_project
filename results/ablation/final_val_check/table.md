Split: val. Checkpoint: checkpoints/no_outages.pt. Clipping: True. Mean over 10 noise seeds. Network evaluations per sample = steps.

| Schedule file | Steps | Schedule | Dramp_raw | Dramp_anom | p95_err_raw | p99_err_raw | p95_err_anom | p99_err_anom | power_w1 | acf_err | frac_out_of_range |
|---|---|---|---|---|---|---|---|---|---|---|---|
| control_S5.json | 5 | uniform | 0.2256 | 0.2327 | 0.1832 | 0.2302 | 0.1913 | 0.2131 | 0.0716 | 0.0437 | 0.0000 |
| control_S5.json | 5 | ramp_aware | 0.0588 | 0.0652 | 0.0601 | 0.0292 | 0.0687 | 0.0156 | 0.0695 | 0.0351 | 0.0000 |
| ramp_aware_S5.json | 5 | uniform | 0.2256 | 0.2327 | 0.1832 | 0.2302 | 0.1913 | 0.2131 | 0.0716 | 0.0437 | 0.0000 |
| ramp_aware_S5.json | 5 | ramp_aware | 0.0335 | 0.0402 | 0.0342 | 0.0119 | 0.0433 | 0.0238 | 0.0798 | 0.0343 | 0.0000 |
| control_S10.json | 10 | uniform | 0.1065 | 0.1136 | 0.0878 | 0.0951 | 0.0964 | 0.0772 | 0.0722 | 0.0369 | 0.0000 |
| control_S10.json | 10 | ramp_aware | 0.0294 | 0.0248 | 0.0130 | 0.0629 | 0.0049 | 0.0795 | 0.0804 | 0.0343 | 0.0000 |
| ramp_aware_S10.json | 10 | uniform | 0.1065 | 0.1136 | 0.0878 | 0.0951 | 0.0964 | 0.0772 | 0.0722 | 0.0369 | 0.0000 |
| ramp_aware_S10.json | 10 | ramp_aware | 0.0175 | 0.0212 | 0.0047 | 0.0420 | 0.0076 | 0.0584 | 0.0744 | 0.0346 | 0.0000 |
| control_S20.json | 20 | uniform | 0.0190 | 0.0283 | 0.0125 | 0.0231 | 0.0223 | 0.0403 | 0.0737 | 0.0346 | 0.0000 |
| control_S20.json | 20 | ramp_aware | 0.0970 | 0.0878 | 0.0714 | 0.1386 | 0.0605 | 0.1563 | 0.0756 | 0.0328 | 0.0000 |
| ramp_aware_S20.json | 20 | uniform | 0.0190 | 0.0283 | 0.0125 | 0.0231 | 0.0223 | 0.0403 | 0.0737 | 0.0346 | 0.0000 |
| ramp_aware_S20.json | 20 | ramp_aware | 0.0190 | 0.0283 | 0.0125 | 0.0231 | 0.0223 | 0.0403 | 0.0737 | 0.0346 | 0.0000 |
| control_S25.json | 25 | uniform | 0.0324 | 0.0284 | 0.0162 | 0.0665 | 0.0066 | 0.0842 | 0.0752 | 0.0336 | 0.0000 |
| control_S25.json | 25 | ramp_aware | 0.0861 | 0.0768 | 0.0609 | 0.1269 | 0.0500 | 0.1439 | 0.0752 | 0.0330 | 0.0000 |
| ramp_aware_S25.json | 25 | uniform | 0.0324 | 0.0284 | 0.0162 | 0.0665 | 0.0066 | 0.0842 | 0.0752 | 0.0336 | 0.0000 |
| ramp_aware_S25.json | 25 | ramp_aware | 0.0324 | 0.0284 | 0.0162 | 0.0665 | 0.0066 | 0.0842 | 0.0752 | 0.0336 | 0.0000 |

`D_ramp` difference, uniform minus ramp-aware (positive favours ramp-aware), on seeds pooled:

| Schedule file | Steps | Ramps | Difference | 95% CI, windows | 95% CI, days |
|---|---|---|---|---|---|
| control_S5.json | 5 | raw | 0.1671 | [0.1568, 0.1688] | [0.0530, 0.1692] |
| control_S5.json | 5 | anom | 0.1678 | [0.1568, 0.1692] | [0.0734, 0.1695] |
| ramp_aware_S5.json | 5 | raw | 0.1928 | [0.1669, 0.1996] | [0.0212, 0.2012] |
| ramp_aware_S5.json | 5 | anom | 0.1928 | [0.1718, 0.2001] | [0.0427, 0.2017] |
| control_S10.json | 10 | raw | 0.0772 | [0.0169, 0.1186] | [-0.1166, 0.1310] |
| control_S10.json | 10 | anom | 0.0892 | [0.0339, 0.1165] | [-0.1067, 0.1308] |
| ramp_aware_S10.json | 10 | raw | 0.0912 | [0.0332, 0.1107] | [-0.1000, 0.1154] |
| ramp_aware_S10.json | 10 | anom | 0.0938 | [0.0486, 0.1089] | [-0.0909, 0.1155] |
| control_S20.json | 20 | raw | -0.0787 | [-0.1021, -0.0282] | [-0.1028, 0.0832] |
| control_S20.json | 20 | anom | -0.0599 | [-0.0954, -0.0144] | [-0.1019, 0.0788] |
| ramp_aware_S20.json | 20 | raw | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| ramp_aware_S20.json | 20 | anom | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| control_S25.json | 25 | raw | -0.0541 | [-0.0544, -0.0395] | [-0.0544, 0.0415] |
| control_S25.json | 25 | anom | -0.0489 | [-0.0536, -0.0251] | [-0.0537, 0.0379] |
| ramp_aware_S25.json | 25 | raw | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |
| ramp_aware_S25.json | 25 | anom | 0.0000 | [0.0000, 0.0000] | [0.0000, 0.0000] |

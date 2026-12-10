import argparse
import json

import numpy as np
import pandas as pd

from scripts.ablation import CLIP, N, OUT, ROOT, setup
from scripts.final_eval import load_schedules, paired_bootstrap, per_window
from src.diffusion import ddim_sample, initial_noise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    args = ap.parse_args()
    ds, model, device = setup()
    real = ds.x[args.split]
    days = ds.meta[args.split].day.to_numpy()
    schedules = {s["file"]: s["tau"] for s in load_schedules(ROOT / "results" / "schedules")}
    rows = []
    for S in (5, 10, 20, 25):
        pooled = {}
        for name in ("control", "ramp_aware"):
            tau = schedules[f"{name}_S{S}.json"]
            pooled[name] = np.concatenate([
                ddim_sample(model, initial_noise(N, seed), tau, device, clip_x0=CLIP).numpy()
                for seed in range(300, 310)])
        for kind, inc in (("raw", None), ("anom", ds.mean_increment)):
            point, ci = paired_bootstrap(
                per_window(pooled["control"], ds.daytime, inc),
                per_window(pooled["ramp_aware"], ds.daytime, inc),
                per_window(real, ds.daytime, inc), days, 1000)
            rows.append(dict(steps=S, ramps=kind, control_minus_aware=point,
                             windows_lo=ci["windows"][0], windows_hi=ci["windows"][1],
                             days_lo=ci["days"][0], days_hi=ci["days"][1]))
        print(f"S={S} done", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"aware_vs_control_{args.split}.csv", index=False)
    print(json.dumps(table.round(4).to_dict("records"), indent=1))


if __name__ == "__main__":
    main()

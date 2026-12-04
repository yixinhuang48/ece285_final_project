import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import build_dataset
from src.diffusion import (T, ddim_sample, get_device, initial_noise, load_checkpoint,
                           uniform_schedule)
from src.metrics import evaluate, ramps, tail_w1

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["Dramp_raw", "Dramp_anom", "p95_err_raw", "p99_err_raw", "p95_err_anom",
           "p99_err_anom", "power_w1", "acf_err"]


def load_schedules(folder):
    schedules = []
    for path in sorted(Path(folder).glob("*.json")):
        spec = json.loads(path.read_text())
        S, tau = spec["S"], spec["tau"]
        valid = (len(tau) == S + 1 and tau[0] == 0 and tau[-1] == T
                 and all(isinstance(t, int) for t in tau)
                 and all(a < b for a, b in zip(tau, tau[1:])))
        if not valid:
            raise ValueError(f"{path.name}: tau must be {S + 1} increasing integers from 0 to {T}")
        schedules.append(dict(spec, file=path.name))
    if not schedules:
        raise FileNotFoundError(f"no schedule files in {folder}")
    return sorted(schedules, key=lambda s: (s["S"], s["file"]))


def resample_days(days, rng):
    unique = np.unique(days)
    picked = rng.choice(unique, len(unique))
    return np.concatenate([np.flatnonzero(days == d) for d in picked])


def paired_bootstrap(gen_uniform, gen_aware, real, days, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    n = len(gen_uniform)
    out = {}
    for unit in ("windows", "days"):
        diffs = np.empty(n_boot)
        for b in range(n_boot):
            g = rng.integers(0, n, n)
            r = (rng.integers(0, len(real), len(real)) if unit == "windows"
                 else resample_days(days, rng))
            target = real[r].ravel()
            diffs[b] = (tail_w1(gen_uniform[g].ravel(), target)
                        - tail_w1(gen_aware[g].ravel(), target))
        out[unit] = [float(v) for v in np.percentile(diffs, [2.5, 97.5])]
    point = tail_w1(gen_uniform.ravel(), real.ravel()) - tail_w1(gen_aware.ravel(), real.ravel())
    return float(point), out


def per_window(x, daytime, mean_increment):
    return ramps(x, daytime, mean_increment).reshape(len(x), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--ckpt", default="checkpoints/baseline.pt")
    ap.add_argument("--clip", action="store_true")
    ap.add_argument("--schedules", default="results/schedules")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(300, 310)))
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    schedules = load_schedules(ROOT / args.schedules)
    out = ROOT / (args.out or f"results/final_{args.split}")
    out.mkdir(parents=True, exist_ok=True)

    device = get_device()
    saved = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=True)["args"]
    ds = build_dataset(drop_outages=saved["drop_outages"])
    model = load_checkpoint(ROOT / args.ckpt, device)
    real = ds.x[args.split]
    days = ds.meta[args.split].day.to_numpy()
    clip = (-1.0, 1.0) if args.clip else None

    rows, differences = [], []
    for spec in schedules:
        S = spec["S"]
        pair = {"uniform": uniform_schedule(S), "ramp_aware": spec["tau"]}
        gens = {name: [] for name in pair}
        for seed in args.seeds:
            x_T = initial_noise(args.n, seed)
            for name, tau in pair.items():
                gen = ddim_sample(model, x_T, tau, device, clip_x0=clip).numpy()
                gens[name].append(gen)
                m = evaluate(gen, real, ds.daytime, ds.mean_increment)
                rows.append(dict(file=spec["file"], steps=S, schedule=name, seed=seed,
                                 frac_out_of_range=float(np.mean(np.abs(gen).max(1) > 1.5)),
                                 **{k: m[k] for k in METRICS}))
        pooled = {name: np.concatenate(g) for name, g in gens.items()}
        for kind, inc in (("raw", None), ("anom", ds.mean_increment)):
            point, ci = paired_bootstrap(
                per_window(pooled["uniform"], ds.daytime, inc),
                per_window(pooled["ramp_aware"], ds.daytime, inc),
                per_window(real, ds.daytime, inc), days, args.n_boot)
            differences.append(dict(file=spec["file"], steps=S, ramps=kind,
                                    lam=spec.get("lambda"), uniform_minus_aware=point,
                                    ci95_windows=ci["windows"], ci95_days=ci["days"]))
        print(f"{spec['file']} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_seed.csv", index=False)
    summary = df.drop(columns="seed").groupby(["file", "steps", "schedule"], sort=False).mean()
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    config = dict(split=args.split, ckpt=args.ckpt, clip=args.clip, n=args.n, seeds=args.seeds,
                  n_boot=args.n_boot, real_windows=len(real), real_days=len(np.unique(days)))
    (out / "differences.json").write_text(
        json.dumps(dict(config=config, differences=differences), indent=2))

    cols = METRICS + ["frac_out_of_range"]
    lines = [f"Split: {args.split}. Checkpoint: {args.ckpt}. Clipping: {args.clip}. "
             f"Mean over {len(args.seeds)} noise seeds. Network evaluations per sample = steps.", "",
             "| Schedule file | Steps | Schedule | " + " | ".join(cols) + " |",
             "|---|---|---|" + "---|" * len(cols)]
    for (file, S, name), r in summary.iterrows():
        lines.append(f"| {file} | {S} | {name} | " + " | ".join(f"{r[c]:.4f}" for c in cols) + " |")
    lines += ["", "`D_ramp` difference, uniform minus ramp-aware (positive favours ramp-aware), "
              "on seeds pooled:", "",
              "| Schedule file | Steps | Ramps | Difference | 95% CI, windows | 95% CI, days |",
              "|---|---|---|---|---|---|"]
    for d in differences:
        w, k = d["ci95_windows"], d["ci95_days"]
        lines.append(f"| {d['file']} | {d['steps']} | {d['ramps']} | {d['uniform_minus_aware']:.4f} "
                     f"| [{w[0]:.4f}, {w[1]:.4f}] | [{k[0]:.4f}, {k[1]:.4f}] |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

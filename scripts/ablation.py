import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import build_dataset
from src.diffusion import (SIGMA, ddim_sample, get_device, initial_noise, load_checkpoint,
                           remove_steps, uniform_schedule)
from src.metrics import ramps, tail_w1

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ablation"
CLIP = (-1.0, 1.0)
TAU0 = uniform_schedule(50)
BLOCKS = [[int(k) for k in b] for b in np.array_split(np.arange(1, 50), 10)]
KINDS = ("raw", "anom")
SPLITS = ("val", "train")
N = 2048


def setup():
    device = get_device()
    ds = build_dataset(drop_outages=True)
    model = load_checkpoint(ROOT / "checkpoints" / "no_outages.pt", device)
    return ds, model, device


def targets(ds):
    out = {}
    for kind, inc in (("raw", None), ("anom", ds.mean_increment)):
        for split in SPLITS:
            out[kind, split] = ramps(ds.x[split], ds.daytime, inc)
    return out


def score(gen, ds, real):
    out = {}
    for kind, inc in (("raw", None), ("anom", ds.mean_increment)):
        g = ramps(gen, ds.daytime, inc)
        for split in SPLITS:
            out[f"{kind}_{split}"] = tail_w1(g, real[kind, split])
    return out


def ablate(sets, seeds, ds, model, device):
    real = targets(ds)
    rows = []
    for seed in seeds:
        x_T = initial_noise(N, seed)
        base = score(ddim_sample(model, x_T, TAU0, device, clip_x0=CLIP).numpy(), ds, real)
        for name, idx in sets:
            tau = remove_steps(TAU0, idx)
            d = score(ddim_sample(model, x_T, tau, device, clip_x0=CLIP).numpy(), ds, real)
            for key, value in d.items():
                kind, split = key.split("_")
                rows.append(dict(seed=seed, set=name, ramps=kind, split=split,
                                 base=base[key], removed=value, importance=value - base[key]))
        print(f"seed {seed} done", flush=True)
    return pd.DataFrame(rows)


def summarize(df):
    g = df.groupby(["ramps", "split", "set"], sort=False)
    out = g[["base", "removed", "importance"]].mean()
    out["std"] = g.importance.std()
    return out.reset_index()


def predictor(ds, model, device, seed=100):
    eps = {}

    def callback(k, t, x, e, x0, start):
        eps.setdefault(k, []).append(e.cpu().numpy())

    ddim_sample(model, initial_noise(N, seed), TAU0, device, callback=callback, clip_x0=CLIP)
    g = {k: np.concatenate(v) for k, v in eps.items()}
    rows = []
    for k in range(1, 50):
        jump = abs(SIGMA[TAU0[k - 1]] - SIGMA[TAU0[k]])
        norm = np.linalg.norm(g[k] - g[k + 1], axis=1).mean()
        rows.append(dict(k=k, t=TAU0[k], predictor=float(jump * norm)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["blocks", "single", "predictor"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ds, model, device = setup()
    if args.stage == "predictor":
        predictor(ds, model, device).to_csv(OUT / "predictor.csv", index=False)
        return
    if args.stage == "blocks":
        sets = [(i, b) for i, b in enumerate(BLOCKS)]
        seeds = range(100, 110)
    else:
        sets = [(k, [k]) for k in range(1, 50)]
        seeds = range(100, 103)
    df = ablate(sets, seeds, ds, model, device)
    df.to_csv(OUT / f"{args.stage}_per_seed.csv", index=False)
    summary = summarize(df)
    summary.to_csv(OUT / f"{args.stage}_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

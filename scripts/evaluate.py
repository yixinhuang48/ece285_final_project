import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data import build_dataset, outage_mask
from src.diffusion import (T, ddim_sample, ddpm_sample, get_device, initial_noise,
                           load_checkpoint, uniform_schedule)
from src.metrics import evaluate, ramps, tail_w1

ROOT = Path(__file__).resolve().parents[1]
TABLE_COLS = ["Dramp_raw", "Dramp_anom", "p95_err_raw", "p99_err_raw", "power_w1", "acf_err"]


def gaussian_baseline(train, n, seed):
    rng = np.random.default_rng(seed)
    cov = np.cov(train, rowvar=False)
    w, V = np.linalg.eigh(cov)
    z = rng.standard_normal((n, train.shape[1]))
    return (train.mean(0) + z @ (V * np.sqrt(np.clip(w, 0, None))).T).astype(np.float32)


def bootstrap_ci(gen, real, daytime, m, n_boot=500, seed=0):
    rng = np.random.default_rng(seed)
    vals = [tail_w1(ramps(gen[rng.integers(0, len(gen), len(gen))], daytime, m),
                    ramps(real[rng.integers(0, len(real), len(real))], daytime, m))
            for _ in range(n_boot)]
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/baseline.pt")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, nargs="+", default=[5, 10, 20, 25, 50, 100, 1000])
    ap.add_argument("--out", default="results")
    ap.add_argument("--clip", action="store_true")
    args = ap.parse_args()

    out = ROOT / args.out
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    device = get_device()
    train_args = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=True)["args"]
    ds = build_dataset(drop_outages=train_args["drop_outages"])
    model = load_checkpoint(ROOT / args.ckpt, device)
    daytime, m = ds.daytime, ds.mean_increment

    rows, samples = [], {}

    def record(method, nfe, seed, gen):
        for split in ("val", "test"):
            rows.append(dict(method=method, nfe=nfe, seed=seed, split=split,
                             **evaluate(gen, ds.x[split], daytime, m)))

    runs = [("DDPM", T)] + [("DDIM", S) for S in args.steps]
    for method, S in runs:
        for seed in range(args.seeds):
            t0 = time.time()
            x_T = initial_noise(args.n, seed)
            if method == "DDPM":
                gen = ddpm_sample(model, x_T, seed, device).numpy()
            else:
                gen = ddim_sample(model, x_T, uniform_schedule(S), device,
                                  clip_x0=(-1.0, 1.0) if args.clip else None).numpy()
            np.save(out / "samples" / f"{method}_{S}_seed{seed}.npy", gen)
            samples.setdefault((method, S), gen)
            record(method, S, seed, gen)
            r = rows[-1]
            print(f"{method} S={S} seed={seed} test Dramp_raw={r['Dramp_raw']:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    record("Real train days", 0, 0, ds.x["train"])
    record("Real val days", 0, 0, ds.x["val"])
    for seed in range(args.seeds):
        record("Gaussian fit", 0, seed, gaussian_baseline(ds.x["train"], args.n, seed))

    df = pd.DataFrame(rows)
    df = df[~((df.method == "Real val days") & (df.split == "val"))]
    df.to_csv(out / "metrics_per_seed.csv", index=False)
    keys = ["split", "method", "nfe"]
    summary = df.drop(columns="seed").groupby(keys, sort=False).agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(out / "metrics_summary.csv", index=False)

    lines = []
    for split in ("test", "val"):
        lines += [f"### Scored against {split} days", "",
                  "| Method | Steps | " + " | ".join(TABLE_COLS) + " |",
                  "|---|---|" + "---|" * len(TABLE_COLS)]
        for (s, method, nfe), r in summary.iterrows():
            if s != split:
                continue
            cells = []
            for c in TABLE_COLS:
                mean, std = r[f"{c}_mean"], r[f"{c}_std"]
                cells.append(f"{mean:.4f}" + ("" if np.isnan(std) else f" ± {std:.4f}"))
            lines.append(f"| {method} | {nfe or '–'} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "baseline_table.md").write_text("\n".join(lines))

    gate = {}
    for name, mm in (("raw", None), ("anom", m)):
        floor = tail_w1(ramps(ds.x["val"], daytime, mm), ramps(ds.x["test"], daytime, mm))
        ddpm = df[(df.method == "DDPM") & (df.split == "test")][f"Dramp_{name}"].mean()
        gate[name] = dict(
            noise_floor_val_vs_test=floor,
            noise_floor_ci95=bootstrap_ci(ds.x["val"], ds.x["test"], daytime, mm),
            ddpm_vs_test=float(ddpm),
            ddpm_ci95_seed0=bootstrap_ci(samples[("DDPM", T)], ds.x["test"], daytime, mm),
            passes=bool(ddpm <= floor))

    def nn_dist(a):
        b = ds.x["train"]
        d2 = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
        return np.sqrt(np.clip(d2.min(1), 0, None) / a.shape[1])

    memo = {k: dict(median=float(np.median(v)), frac_below_0p01=float(np.mean(v < 0.01)))
            for k, v in (("ddpm", nn_dist(samples[("DDPM", T)])),
                         ("real_val", nn_dist(ds.x["val"])),
                         ("real_test", nn_dist(ds.x["test"])))}
    g = samples[("DDPM", T)]
    checks = dict(ddim_clipped=args.clip, gate=gate, nearest_train_rmse=memo,
                  ddpm_frac_values_below_minus_1p02=float(np.mean(g < -1.02)),
                  outage_windows={s: int(outage_mask((ds.x[s] + 1) / 2).sum()) for s in ds.x},
                  window_counts={s: len(ds.x[s]) for s in ds.x})
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))

    make_figures(ds, samples, summary, gate, out / "figures")
    log = out / "train_log.json"
    if log.exists():
        h = pd.DataFrame(json.loads(log.read_text())["history"])
        plt.figure(figsize=(6, 3.5))
        plt.plot(h.step, h.train_loss, label="train")
        plt.plot(h.step, h.val_loss, label="validation (EMA)")
        plt.xlabel("optimizer step"); plt.ylabel("noise-prediction MSE"); plt.legend()
        plt.tight_layout(); plt.savefig(out / "figures" / "training_curve.png", dpi=150)
        plt.close()


def make_figures(ds, samples, summary, gate, fig_dir):
    hours = np.arange(96) / 4
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 4, figsize=(12, 5), sharex=True, sharey=True)
    for row, (name, x) in enumerate((("Real test", ds.x["test"]),
                                     ("DDPM", samples[("DDPM", T)]))):
        for ax, i in zip(axes[row], rng.choice(len(x), 4, replace=False)):
            ax.plot(hours, (x[i] + 1) / 2, lw=1)
        axes[row, 0].set_ylabel(f"{name}\nP / C")
    for ax in axes[1]:
        ax.set_xlabel("hour")
    plt.tight_layout(); plt.savefig(fig_dir / "samples.png", dpi=150); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (title, m) in zip(axes, (("raw ramps", None),
                                     ("anomalous ramps", ds.mean_increment))):
        curves = [("real test", ds.x["test"]), ("real val", ds.x["val"]),
                  ("DDPM 1000", samples[("DDPM", T)])]
        curves += [(f"DDIM {S}", samples[("DDIM", S)]) for S in (10, 50)
                   if ("DDIM", S) in samples]
        for label, x in curves:
            r = np.sort(ramps(x, ds.daytime, m))
            ax.semilogy(r, 1 - np.arange(len(r)) / len(r), label=label, lw=1.2)
        ax.set_title(title); ax.set_xlabel("ramp magnitude (normalized units)")
        ax.set_ylim(5e-4, 1)
    axes[0].set_ylabel("P(ramp ≥ r)"); axes[0].legend()
    plt.tight_layout(); plt.savefig(fig_dir / "ramp_ccdf.png", dpi=150); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, ("raw", "anom")):
        s = summary.loc["test"]
        d = s.loc["DDIM"].sort_index()
        ax.errorbar(d.index, d[f"Dramp_{name}_mean"], d[f"Dramp_{name}_std"],
                    marker="o", label="uniform DDIM")
        ax.axhline(s.loc[("DDPM", T)][f"Dramp_{name}_mean"], color="C1", ls="--",
                   label="DDPM 1000")
        ax.axhline(gate[name]["noise_floor_val_vs_test"], color="gray", ls=":",
                   label="real val vs test")
        ax.set_xscale("log"); ax.set_xlabel("sampling steps S")
        ax.set_ylabel(f"D_ramp ({name}), test"); ax.legend()
    plt.tight_layout(); plt.savefig(fig_dir / "dramp_vs_steps.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()

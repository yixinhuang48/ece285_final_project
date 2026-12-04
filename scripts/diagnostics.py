import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.evaluate import gaussian_baseline
from scripts.final_eval import resample_days
from src.data import build_dataset
from src.metrics import ramps, tail_w1, w1

ROOT = Path(__file__).resolve().parents[1]


def structure(x, real, daytime, threshold):
    night = np.setdiff1d(np.arange(x.shape[1]), np.arange(daytime.min() - 1, daytime.max() + 3))
    g = ramps(x, daytime).reshape(len(x), -1)
    r = ramps(real, daytime).reshape(len(real), -1)
    return dict(daily_max_ramp_w1=w1(g.max(1), r.max(1)),
                ramps_per_day_w1=w1((g > threshold).sum(1), (r > threshold).sum(1)),
                days_without_large_ramp=float(np.mean((g > threshold).sum(1) == 0)),
                night_rms=float(np.sqrt(np.mean(((x[:, night] + 1) / 2) ** 2))),
                negative_power=float(np.mean((x + 1) / 2 < -0.01)))


def day_interval(gen, real, days, daytime, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    g = ramps(gen, daytime).reshape(len(gen), -1)
    r = ramps(real, daytime).reshape(len(real), -1)
    vals = [tail_w1(g[rng.integers(0, len(g), len(g))].ravel(), r[resample_days(days, rng)].ravel())
            for _ in range(n_boot)]
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/chosen")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    out = ROOT / args.dir
    ds = build_dataset(drop_outages=True)
    test, days = ds.x["test"], ds.meta["test"].day.to_numpy()
    threshold = float(np.quantile(ramps(ds.x["train"], ds.daytime), 0.95))

    def load(name):
        return [np.load(out / "samples" / f"{name}_seed{s}.npy") for s in range(3)]

    sources = {"DDPM 1000": load("DDPM_1000")}
    sources.update({f"DDIM {S} (clipped)": load(f"DDIM_{S}") for S in (10, 25, 50, 1000)})
    sources["Gaussian fit"] = [gaussian_baseline(ds.x["train"], 2048, s) for s in range(3)]
    sources["Real val days"] = [ds.x["val"]]
    sources["Real train days"] = [ds.x["train"]]
    sources["Real test days"] = [test]

    rows = []
    for name, gens in sources.items():
        row = pd.DataFrame([structure(g, test, ds.daytime, threshold) for g in gens]).mean().to_dict()
        if name != "Real test days":
            pooled = np.concatenate(gens)
            row["Dramp_raw"] = tail_w1(ramps(pooled, ds.daytime), ramps(test, ds.daytime))
            lo, hi = day_interval(pooled, test, days, ds.daytime, args.n_boot)
            row.update(Dramp_day_lo=lo, Dramp_day_hi=hi)
        rows.append(dict(source=name, **row))
        print(name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "diagnostics.csv", index=False)
    print(f"large-ramp threshold {threshold:.4f}")
    print(df.round(4).to_string(index=False))

    hours = np.arange(96) / 4
    shown = ["Real test days", "DDPM 1000", "DDIM 50 (clipped)", "Gaussian fit"]
    fig, axes = plt.subplots(len(shown), 4, figsize=(11, 7), sharex=True, sharey=True)
    rng = np.random.default_rng(0)
    for row, name in enumerate(shown):
        x = sources[name][0]
        for ax, i in zip(axes[row], rng.choice(len(x), 4, replace=False)):
            ax.plot(hours, (x[i] + 1) / 2, lw=0.9)
        axes[row, 0].set_ylabel(name.replace(" (clipped)", "") + "\nP / C", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("hour")
    plt.tight_layout()
    plt.savefig(out / "figures" / "generator_comparison.png", dpi=150)


if __name__ == "__main__":
    main()

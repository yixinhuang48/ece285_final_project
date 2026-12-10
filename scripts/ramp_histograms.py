from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import build_dataset
from src.metrics import ramps

RESULTS_DIR = Path('results/trajectory')
FIGURES_DIR = RESULTS_DIR / 'figures'
SCHEDULES = (50, 1000)
SEEDS = (0, 1, 2)


def extreme_histogram(x, ds, kind):
    if x.ndim != 2 or x.shape[1] != 96 or not len(x):
        raise ValueError(f'Expected nonempty (N, 96) windows, got {x.shape}')
    m = None if kind == 'raw' else ds.mean_increment
    r = ramps(x, ds.daytime, m).reshape(-1, len(ds.daytime))
    flat = r.ravel()
    if not np.isfinite(flat).all():
        raise ValueError('Nonfinite ramp values')
    k = int(np.ceil(round(0.05 * flat.size, 9)))
    # Select exactly k entries; stable sorting resolves ties by input order.
    top = np.argsort(-flat, kind='stable')[:k]
    counts = np.bincount(top % r.shape[1], minlength=r.shape[1])
    return 100 * counts / k, k, float(flat[top[-1]])


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ds = build_dataset(drop_outages=True)
    datasets = [('real', -1, ds.x['val'])]
    for steps in SCHEDULES:
        for seed in SEEDS:
            x = np.load(RESULTS_DIR / f'generated_S{steps}_seed{seed}.npy')
            datasets.append((f'DDIM-{steps}', seed, x))
    rows = []
    for kind in ('raw', 'anom'):
        for name, seed, x in datasets:
            pct, k, cutoff = extreme_histogram(x, ds, kind)
            for i, p in zip(ds.daytime, pct):
                rows.append(dict(kind=kind, dataset=name, seed=seed,
                                 clock_index=int(i), hour=i / 4,
                                 percentage=p, n_extreme=k, cutoff=cutoff))
            print(f'{kind:4} {name:10} seed={seed:2} windows={len(x):4} '
                  f'top ramps={k:5} cutoff={cutoff:.5f} sum={pct.sum():.2f}%')
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / 'ramp_histograms.csv', index=False)
    agg = df.groupby(['kind', 'dataset', 'clock_index', 'hour'], as_index=False).agg(
        mean=('percentage', 'mean'), std=('percentage', 'std'))
    agg['std'] = agg['std'].fillna(0)
    agg.to_csv(RESULTS_DIR / 'ramp_histograms_summary.csv', index=False)
    plot(agg)


def plot(agg):
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True)
    for ax, kind in zip(axes, ('raw', 'anom')):
        for name, color in [('real', 'black'), ('DDIM-50', 'tab:blue'), ('DDIM-1000', 'tab:orange')]:
            g = agg[(agg.kind == kind) & (agg.dataset == name)].sort_values('hour')
            h, y, s = (g[c].to_numpy() for c in ('hour', 'mean', 'std'))
            # Plot each 15-minute interval at its starting clock time.
            edges = np.arange(97) / 4
            full = np.zeros(96)
            full[g.clock_index.to_numpy(dtype=int)] = y
            ax.stairs(full, edges, color=color, label='Real validation' if name == 'real' else name,
                      linestyle='--' if name == 'real' else '-', linewidth=1.5)
            if name != 'real':
                spread = np.zeros(96)
                spread[g.clock_index.to_numpy(dtype=int)] = s
                lo, hi = np.maximum(0, full-spread), full+spread
                ax.fill_between(edges, np.r_[lo, lo[-1]], np.r_[hi, hi[-1]],
                                step='post', color=color, alpha=.15)
        ax.set_title('Raw ramps' if kind == 'raw' else 'Anomalous ramps')
        ax.set_ylabel('Extreme ramps (%)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel('Time of day (interval start)')
    axes[-1].set_xlim(0, 24)
    axes[-1].set_xticks(np.arange(0, 25, 3))
    axes[-1].set_xticklabels([f'{h:02d}:00' for h in range(0, 25, 3)])
    fig.suptitle('Time-of-day distribution of top-5% ramps')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIGURES_DIR / f'ramp_histograms.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()

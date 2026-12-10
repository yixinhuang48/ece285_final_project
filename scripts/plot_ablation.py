import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.ablation import BLOCKS, OUT, ROOT

FIGURES = OUT / "figures"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def block_importance():
    df = pd.read_csv(OUT / "blocks_summary.csv")
    labels = [f"{20 * b[0]}-{20 * b[-1]}" for b in BLOCKS]
    x = np.arange(len(BLOCKS))
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.2), sharey=True, constrained_layout=True)
    for ax, kind in zip(axes, ("raw", "anom")):
        for split, shift, name in (("val", -0.2, "Validation days"), ("train", 0.2, "Training days")):
            g = df[(df.ramps == kind) & (df.split == split)].sort_values("set")
            ax.bar(x + shift, g.importance, 0.4, yerr=g["std"], capsize=2, label=name)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title("Raw ramps" if kind == "raw" else "Anomalous ramps", fontsize=10)
        ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=6)
        ax.set_xlabel("Timesteps removed (block)", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("I(B)", fontsize=8)
    axes[0].legend(fontsize=7)
    save(fig, "block_importance")


def predictor_table():
    pred = pd.read_csv(OUT / "predictor.csv").set_index("k").predictor
    blocks = pd.read_csv(OUT / "blocks_summary.csv")
    single = pd.read_csv(OUT / "single_summary.csv")
    rows, points = [], {}
    for kind in ("raw", "anom"):
        for split in ("val", "train"):
            b = blocks[(blocks.ramps == kind) & (blocks.split == split)].sort_values("set")
            s = single[(single.ramps == kind) & (single.split == split)].sort_values("set")
            data = {
                "block_sum": ([pred[idx].sum() for idx in BLOCKS], b.importance.abs()),
                "block_mean": ([pred[idx].mean() for idx in BLOCKS], b.importance.abs()),
                "single": (pred.to_numpy(), s.importance.abs()),
            }
            for level, (x, y) in data.items():
                x, y = np.asarray(x), np.asarray(y)
                rho = pd.Series(x).rank().corr(pd.Series(y).rank())
                rows.append(dict(level=level, ramps=kind, split=split, spearman=rho))
                points[level, kind, split] = (x, y)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "spearman.csv", index=False)
    return table, points


def predictor_figure(table, points):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), constrained_layout=True)
    for ax, level, title in ((axes[0], "block_sum", "Blocks"), (axes[1], "single", "Single steps")):
        x, y = points[level, "raw", "val"]
        rho = table[(table.level == level) & (table.ramps == "raw") & (table.split == "val")]
        ax.scatter(x, y, s=18)
        ax.set_title(f"{title} (Spearman {rho.spearman.item():.2f})", fontsize=10)
        ax.set_xlabel("Proposition 3 predictor")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("|I|, raw, validation")
    save(fig, "predictor")


def comparison_figure():
    path = ROOT / "results" / "final_test" / "summary.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), constrained_layout=True)
    for ax, col, title in ((axes[0], "Dramp_raw", "Raw ramps"), (axes[1], "Dramp_anom", "Anomalous ramps")):
        aware = df[(df.schedule == "ramp_aware") & df.file.str.startswith("ramp_aware")]
        control = df[(df.schedule == "ramp_aware") & df.file.str.startswith("control")]
        uniform = df[(df.schedule == "uniform") & df.file.str.startswith("control")]
        for g, name, marker in ((uniform, "Uniform", "o"), (aware, "Ramp-aware", "s"),
                                (control, "Quadratic control", "^")):
            g = g.sort_values("steps")
            ax.plot(g.steps, g[col], marker=marker, label=name)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Sampling steps")
        ax.set_xticks([5, 10, 20, 25])
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Test D_ramp")
    axes[0].legend(fontsize=8)
    save(fig, "final_comparison")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    block_importance()
    table, points = predictor_table()
    predictor_figure(table, points)
    comparison_figure()
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

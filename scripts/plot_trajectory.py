from pathlib import Path
from src.diffusion import SIGMA
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results/trajectory")
FIGURES_DIR = RESULTS_DIR / "figures"

METRICS = [
    "p95",
    "p99",
    "cvar95",
    "cvar99",
]

SCHEDULES = [50, 1000]
def aggregate_results(df):
    metric_cols = [
        f"{metric}_{kind}"
        for kind in ["raw", "anom"]
        for metric in METRICS
    ]

    grouped = df.groupby(
        ["steps", "t", "sigma"]
    )[metric_cols].agg(["mean", "std"])

    grouped.columns = [
        f"{metric}_{stat}"
        for metric, stat in grouped.columns
    ]

    return grouped.reset_index()
def proposition1_thresholds(real):
    rows = []

    for kind in ["raw", "anom"]:
        for metric in ["p95", "p99"]:
            r = float(real[f"{metric}_{kind}"])

            sigma_target = r / np.sqrt(2)

            t_target = int(
                np.argmin(np.abs(SIGMA - sigma_target))
            )

            rows.append({
                "kind": kind,
                "metric": metric,
                "r": r,
                "sigma_target": sigma_target,
                "t_target": t_target,
            })

    return pd.DataFrame(rows)
def plot_trajectory(agg, real, kind, x_axis):
    fig, axes = plt.subplots(
        2, 2,
        figsize=(6, 4.8),
        constrained_layout=True,
    )

    for ax, metric in zip(axes.ravel(), METRICS):
        col = f"{metric}_{kind}"

        for steps in SCHEDULES:
            sub = agg[agg["steps"] == steps].copy()

            # Zero cannot be displayed on a log axis
            if x_axis == "sigma":
                sub = sub[sub["sigma"] > 0]

            sub = sub.sort_values(
                x_axis, ascending=False
            )

            x = sub[x_axis].to_numpy()
            mean = sub[f"{col}_mean"].to_numpy()
            std = sub[f"{col}_std"].to_numpy()

            line, = ax.plot(
                x,
                mean,
                label=f"DDIM-{steps}",
                linewidth=1.8,
            )

            ax.fill_between(
                x,
                mean - std,
                mean + std,
                color=line.get_color(),
                alpha=0.2,
            )

        ax.axhline(
            real[col],
            color="black",
            linestyle="--",
            linewidth=1.2,
            label="Real validation",
        )
        # Proposition 1 threshold overlays
        for q, color in [
            ("p95", "green"),
            ("p99", "purple"),
        ]:
            r = float(real[f"{q}_{kind}"])
            sigma_target = r / np.sqrt(2)

            if x_axis == "sigma":
                threshold = sigma_target
            else:
                threshold = int(
                    np.argmin(
                        np.abs(SIGMA - sigma_target)
                    )
                )

            ax.axvline(
                threshold,
                color=color,
                linestyle=":",
                linewidth=1.3,
                label=f"Prop. 1 ({q.upper()})",
            )

        if x_axis == "sigma":
            ax.set_xscale("log")
            ax.set_xlabel("Noise level")
        else:
            ax.set_xlabel("Diffusion timestep")

        ax.invert_xaxis()
        ax.set_ylabel("Ramp magnitude")
        ax.set_title(metric.upper())
        ax.grid(alpha=0.2)

    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        fontsize=8,
    )

    kind_name = (
        "Raw" if kind == "raw" else "Anomalous"
    )

    fig.suptitle(
        f"{kind_name} ramp statistics during reverse diffusion"
    )

    filename = f"trajectory_{kind}_{x_axis}"

    fig.savefig(
        FIGURES_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        FIGURES_DIR / f"{filename}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)
def plot_compact(agg, real):
    fig, axes = plt.subplots(1, 4, figsize=(7, 2.1), constrained_layout=True)
    for ax, metric in zip(axes, METRICS):
        col = f"{metric}_raw"
        for steps in SCHEDULES:
            sub = agg[(agg["steps"] == steps) & (agg["sigma"] > 0)].sort_values("sigma", ascending=False)
            x = sub["sigma"].to_numpy()
            mean = sub[f"{col}_mean"].to_numpy()
            std = sub[f"{col}_std"].to_numpy()
            line, = ax.plot(x, mean, label=f"DDIM-{steps}", linewidth=1.3)
            ax.fill_between(x, mean - std, mean + std, color=line.get_color(), alpha=0.2)
        ax.axhline(real[col], color="black", linestyle="--", linewidth=1, label="Real validation")
        for q, color in (("p95", "green"), ("p99", "purple")):
            ax.axvline(float(real[f"{q}_raw"]) / np.sqrt(2), color=color, linestyle=":",
                       linewidth=1.2, label=f"Prop. 1 ({q.upper()})")
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_title(metric.upper().replace("CVAR", "CVaR"), fontsize=9)
        ax.set_xlabel("Noise level", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Raw ramp magnitude", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5,
               fontsize=7)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"trajectory_compact.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        RESULTS_DIR / "trajectory_all.csv"
    )

    real = pd.read_csv(
        RESULTS_DIR / "real_validation.csv"
    ).iloc[0]
    thresholds = proposition1_thresholds(real)

    print("\nProposition 1 thresholds:")
    print(thresholds.to_string(index=False))

    thresholds.to_csv(
        RESULTS_DIR / "prop1_thresholds.csv",
        index=False,
    )
    print("Loaded trajectory data:", df.shape)

    agg = aggregate_results(df)

    print("Aggregated data:", agg.shape)

    agg.to_csv(
        RESULTS_DIR / "trajectory_summary.csv",
        index=False,
    )

    plot_compact(agg, real)

    for kind in ["raw", "anom"]:
        for x_axis in ["t", "sigma"]:
            plot_trajectory(
                agg,
                real,
                kind,
                x_axis,
            )

            print(f"Created plot: {kind}, {x_axis}")

    print("\nAll figures saved to:", FIGURES_DIR)


if __name__ == "__main__":
    main()
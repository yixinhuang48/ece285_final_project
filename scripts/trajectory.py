import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data import build_dataset
from src.diffusion import (
    T,
    SIGMA,
    ddim_sample,
    get_device,
    initial_noise,
    load_checkpoint,
    uniform_schedule,
)
from src.metrics import ramps, cvar
def compute_ramp_statistics(x, ds):
    stats = {}

    for name, m in (
        ("raw", None),
        ("anom", ds.mean_increment),
    ):
        r = ramps(x, ds.daytime, m)

        stats[f"p95_{name}"] = float(np.quantile(r, 0.95))
        stats[f"p99_{name}"] = float(np.quantile(r, 0.99))
        stats[f"cvar95_{name}"] = cvar(r, 0.95)
        stats[f"cvar99_{name}"] = cvar(r, 0.99)

    return stats
def run_trajectory(
    model,
    ds,
    device,
    n_samples,
    seed,
    steps,
    batch_size=128,
    record_every=10,
):
    tau = uniform_schedule(steps)
    x_T = initial_noise(n_samples, seed=seed)

    recorded = {}

    def callback(k, t, x_t, eps, x0_hat, batch_start):
        if t % record_every != 0 and k != 1:
            return

        if t not in recorded:
            recorded[t] = np.empty(
                (n_samples, x_T.shape[1]),
                dtype=np.float32,
            )

        batch = x0_hat.detach().cpu().numpy()
        batch_end = batch_start + len(batch)

        recorded[t][batch_start:batch_end] = batch

        if batch_start == 0 and t % 100 == 0:
            print(f"Recording timestep {t}")

    start_time = time.perf_counter()

    gen = ddim_sample(
        model,
        x_T,
        tau,
        device,
        batch_size=batch_size,
        callback=callback,
        clip_x0=(-1, 1),
    ).numpy()

    elapsed = time.perf_counter() - start_time

    # The callback does not run at t = 0
    recorded[0] = gen

    rows = []

    for t in sorted(recorded, reverse=True):
        stats = compute_ramp_statistics(recorded[t], ds)

        rows.append({
            "seed": seed,
            "steps": steps,
            "t": t,
            "sigma": float(SIGMA[t]),
            **stats,
        })

    print(f"Sampling time: {elapsed:.2f} seconds")
    print(f"Recorded timesteps: {len(recorded)}")

    return pd.DataFrame(rows), gen
def main():
    device = get_device()
    print("Device:", device)

    ds = build_dataset(drop_outages=True)

    model = load_checkpoint(
        "checkpoints/no_outages.pt",
        device,
    )

    n_samples = 2048
    seeds = [0, 1, 2]
    schedules = [50, 1000]
    batch_size = 128

    out_dir = Path("results/trajectory")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    # Save real validation statistics
    real_stats = compute_ramp_statistics(ds.x["val"], ds)

    pd.DataFrame([real_stats]).to_csv(
        out_dir / "real_validation.csv",
        index=False,
    )

    total_start = time.perf_counter()

    for steps in schedules:
        for seed in seeds:
            print("\n" + "=" * 60)
            print(f"DDIM steps: {steps}")
            print(f"Seed: {seed}")
            print(f"Samples: {n_samples}")
            print("=" * 60)

            df, gen = run_trajectory(
                model=model,
                ds=ds,
                device=device,
                n_samples=n_samples,
                seed=seed,
                steps=steps,
                batch_size=batch_size,
                record_every=10,
            )

            all_results.append(df)

            # Save individual run immediately
            df.to_csv(
                out_dir / f"trajectory_S{steps}_seed{seed}.csv",
                index=False,
            )

            # Save final generated windows
            np.save(
                out_dir / f"generated_S{steps}_seed{seed}.npy",
                gen,
            )

    results = pd.concat(all_results, ignore_index=True)

    results.to_csv(
        out_dir / "trajectory_all.csv",
        index=False,
    )

    elapsed = time.perf_counter() - total_start

    print("\nAll experiments completed.")
    print(f"Total time: {elapsed / 60:.2f} minutes")
    print(f"Results saved to: {out_dir}")
    print(f"Total rows: {len(results)}")


if __name__ == "__main__":
    main()
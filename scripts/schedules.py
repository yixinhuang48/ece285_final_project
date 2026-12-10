import json

import numpy as np
import pandas as pd

from scripts.ablation import BLOCKS, CLIP, N, OUT, ROOT, setup
from src.diffusion import T, ddim_sample, initial_noise
from src.metrics import ramps, tail_w1

FOLDER = ROOT / "results" / "schedules"
BUDGETS = (5, 10, 20, 25)
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
EDGES = [0] + [20 * b[-1] for b in BLOCKS[:-1]] + [T]


def block_mass(importance, lam, edges=EDGES):
    width = np.diff(edges) / edges[-1]
    positive = np.clip(importance, 0, None)
    if positive.sum() == 0:
        return width
    return (1 - lam) * width + lam * positive / positive.sum()


def make_schedule(importance, S, lam, edges=EDGES):
    mass = block_mass(np.asarray(importance, dtype=float), lam, edges)
    cdf = np.concatenate([[0.0], np.cumsum(mass)])
    cdf /= cdf[-1]
    tau = [0]
    for k in range(1, S):
        u = k / S
        j = int(np.searchsorted(cdf, u - 1e-12)) - 1
        t = edges[j] + (u - cdf[j]) / (cdf[j + 1] - cdf[j]) * (edges[j + 1] - edges[j])
        tau.append(int(np.ceil(round(float(t), 6))))
    tau.append(edges[-1])
    return strictly_increasing(tau)


def strictly_increasing(tau):
    tau = list(tau)
    for k in range(1, len(tau) - 1):
        tau[k] = max(tau[k], tau[k - 1] + 1)
    for k in range(len(tau) - 2, 0, -1):
        tau[k] = min(tau[k], tau[k + 1] - 1)
    return tau


def control_schedule(S):
    return strictly_increasing([int(round(T * (k / S) ** 2)) for k in range(S + 1)])


def block_importance():
    df = pd.read_csv(OUT / "blocks_summary.csv")
    sel = df[(df.ramps == "raw") & (df.split == "val")].sort_values("set")
    return sel.importance.to_numpy()


def main():
    importance = block_importance()
    FOLDER.mkdir(parents=True, exist_ok=True)
    ds, model, device = setup()
    real = ramps(ds.x["val"], ds.daytime)
    noises = {seed: initial_noise(N, seed) for seed in range(200, 210)}
    cache = {}

    def evaluate(tau):
        key = tuple(tau)
        if key not in cache:
            cache[key] = [
                tail_w1(ramps(ddim_sample(model, x_T, tau, device, clip_x0=CLIP).numpy(),
                              ds.daytime), real)
                for x_T in noises.values()]
        return cache[key]

    rows = []
    for S in BUDGETS:
        candidates = {lam: make_schedule(importance, S, lam) for lam in LAMBDAS}
        scores = {lam: evaluate(tau) for lam, tau in candidates.items()}
        control = control_schedule(S)
        for lam, d in scores.items():
            rows.append(dict(S=S, schedule="ramp_aware", lam=lam, mean=np.mean(d),
                             std=np.std(d, ddof=1), tau=" ".join(map(str, candidates[lam]))))
        d = evaluate(control)
        rows.append(dict(S=S, schedule="control", lam=None, mean=np.mean(d),
                         std=np.std(d, ddof=1), tau=" ".join(map(str, control))))
        best = min(LAMBDAS, key=lambda lam: np.mean(scores[lam]))
        for name, lam, tau in (("ramp_aware", best, candidates[best]), ("control", None, control)):
            spec = dict(S=S, **{"lambda": lam}, ramp_type="raw", tau=tau)
            if name == "ramp_aware":
                spec.update(blocks=BLOCKS, importance=[float(v) for v in importance])
            (FOLDER / f"{name}_S{S}.json").write_text(json.dumps(spec) + "\n")
        print(f"S={S} done, lambda={best}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "lambda_selection.csv", index=False)
    print(table.drop(columns="tau").round(4).to_string(index=False))


if __name__ == "__main__":
    main()

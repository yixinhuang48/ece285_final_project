import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import build_dataset
from src.diffusion import ddim_sample, get_device, initial_noise, load_checkpoint, uniform_schedule
from src.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/baseline.pt")
    ap.add_argument("--out", default="results/clip_check.csv")
    ap.add_argument("--steps", type=int, nargs="+", default=[5, 10, 20, 25, 50, 100, 1000])
    args = ap.parse_args()

    device = get_device()
    saved = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=True)["args"]
    ds = build_dataset(drop_outages=saved["drop_outages"])
    model = load_checkpoint(ROOT / args.ckpt, device)

    rows = []
    for S in args.steps:
        for clip in (None, (-1.0, 1.0)):
            for seed in range(3):
                gen = ddim_sample(model, initial_noise(2048, seed), uniform_schedule(S),
                                  device, clip_x0=clip).numpy()
                for split in ("train", "val", "test"):
                    m = evaluate(gen, ds.x[split], ds.daytime, ds.mean_increment)
                    rows.append(dict(steps=S, clip=clip is not None, seed=seed, split=split,
                                     frac_blowup=float(np.mean(np.abs(gen).max(1) > 1.5)),
                                     **{k: m[k] for k in ("Dramp_raw", "Dramp_anom",
                                                          "p95_raw", "p99_raw")}))
            print(f"S={S} clip={clip is not None} done", flush=True)

    df = pd.DataFrame(rows).drop(columns="seed")
    out = df.groupby(["split", "steps", "clip"]).mean().reset_index()
    out.to_csv(ROOT / args.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

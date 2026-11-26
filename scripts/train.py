import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data import build_dataset
from src.diffusion import ABAR, T, get_device, q_sample
from src.model import EpsNet

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-outages", action="store_true")
    ap.add_argument("--out", default="checkpoints/baseline.pt")
    ap.add_argument("--log", default="results/train_log.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    ds = build_dataset(drop_outages=args.drop_outages)
    train = torch.from_numpy(ds.x["train"]).to(device)
    val = torch.from_numpy(ds.x["val"]).to(device)
    abar = torch.tensor(ABAR, dtype=torch.float32, device=device)

    g = torch.Generator().manual_seed(1234)
    val_rep = val.repeat(20, 1)
    val_t = torch.randint(1, T + 1, (len(val_rep),), generator=g).to(device)
    val_eps = torch.randn(val_rep.shape, generator=g).to(device)
    val_xt = q_sample(val_rep, val_t, val_eps, abar)

    model = EpsNet().to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.05)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={n_params} train={len(train)} val={len(val)}", flush=True)

    log, best, running, t0 = [], float("inf"), [], time.time()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        model.train()
        idx = torch.randint(0, len(train), (args.batch_size,), device=device)
        x0 = train[idx]
        t = torch.randint(1, T + 1, (len(x0),), device=device)
        eps = torch.randn_like(x0)
        loss = (model(q_sample(x0, t, eps, abar), t) - eps).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(loss.detach())

        decay = min(args.ema, step / (step + 10))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - decay)

        if step % args.eval_every == 0:
            with torch.no_grad():
                pred = torch.cat([ema(a, b) for a, b in zip(val_xt.split(1024), val_t.split(1024))])
                v = (pred - val_eps).pow(2).mean().item()
            tr = torch.stack(running).mean().item()
            running = []
            log.append(dict(step=step, train_loss=tr, val_loss=v))
            print(f"step {step:6d} train {tr:.5f} val(ema) {v:.5f} {time.time()-t0:.0f}s", flush=True)
            if v < best:
                best = v
                torch.save(dict(model={k: w.cpu() for k, w in ema.state_dict().items()},
                                config=ema.config, step=step, val_loss=v,
                                args=vars(args)), out)

    log_path = ROOT / args.log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(dict(args=vars(args), n_params=n_params,
                                        best_val_loss=best, history=log), indent=2))
    print(f"best val loss {best:.5f} -> {out}")


if __name__ == "__main__":
    main()

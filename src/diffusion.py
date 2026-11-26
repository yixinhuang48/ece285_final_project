import numpy as np
import torch

from .model import EpsNet

T = 1000


def alpha_bars():
    betas = np.linspace(1e-4, 0.02, T, dtype=np.float64)
    return np.concatenate([[1.0], np.cumprod(1 - betas)])


ABAR = alpha_bars()
SIGMA = np.sqrt((1 - ABAR) / ABAR)


def uniform_schedule(S):
    return [int(round(k * T / S)) for k in range(S + 1)]


def remove_steps(tau, idx):
    idx = set(idx)
    if idx & {0, len(tau) - 1}:
        raise ValueError("cannot remove the endpoints 0 and T")
    return [t for k, t in enumerate(tau) if k not in idx]


def q_sample(x0, t, eps, abar):
    a = abar[t][:, None]
    return a.sqrt() * x0 + (1 - a).sqrt() * eps


def initial_noise(n, seed, length=96):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, length, generator=g)


@torch.no_grad()
def ddim_sample(model, x_T, tau, device, batch_size=2048, callback=None, clip_x0=None):
    assert tau[0] == 0 and tau[-1] == T and all(a < b for a, b in zip(tau, tau[1:]))
    model.eval()
    outs = []
    for start in range(0, len(x_T), batch_size):
        x = x_T[start:start + batch_size].to(device)
        y = x / float(np.sqrt(ABAR[T]))
        for k in range(len(tau) - 1, 0, -1):
            t, s = tau[k], tau[k - 1]
            x = y * float(np.sqrt(ABAR[t]))
            eps = model(x, torch.full((len(x),), t, device=device))
            if clip_x0 is not None:
                x0 = (y - float(SIGMA[t]) * eps).clamp(*clip_x0)
                eps = (y - x0) / float(SIGMA[t])
            if callback is not None:
                callback(k, t, x, eps, y - float(SIGMA[t]) * eps, start)
            y = y + float(SIGMA[s] - SIGMA[t]) * eps
        outs.append(y.cpu())
    return torch.cat(outs)


@torch.no_grad()
def ddpm_sample(model, x_T, seed, device, batch_size=2048):
    model.eval()
    g = torch.Generator().manual_seed(seed + 10_000)
    x = x_T.to(device)
    for t in range(T, 0, -1):
        eps = torch.cat([
            model(c, torch.full((len(c),), t, device=device)) for c in x.split(batch_size)])
        beta = 1 - ABAR[t] / ABAR[t - 1]
        mean = (x - float(beta / np.sqrt(1 - ABAR[t])) * eps) / float(np.sqrt(1 - beta))
        if t > 1:
            var = beta * (1 - ABAR[t - 1]) / (1 - ABAR[t])
            z = torch.randn(x.shape, generator=g).to(device)
            x = mean + float(np.sqrt(var)) * z
        else:
            x = mean
    return x.cpu()


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = EpsNet(**ckpt["config"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()

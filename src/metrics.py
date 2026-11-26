import numpy as np


def ramps(x, daytime, mean_increment=None):
    d = x[:, daytime + 1] - x[:, daytime]
    if mean_increment is not None:
        d = d - mean_increment
    return np.abs(d).ravel()


def tail_w1(gen_ramps, real_ramps, q0=0.95):
    R = np.sort(gen_ramps)
    real = np.sort(real_ramps)
    n, N = len(R), len(real)
    mt = int(np.ceil(round((1 - q0) * n, 9)))
    j = np.arange(n - mt + 1, n + 1)
    Q = real[(j * N + n - 1) // n - 1]
    return float(np.mean(np.abs(R[n - mt:] - Q)))


def cvar(r, q):
    k = int(np.ceil(round((1 - q) * len(r), 9)))
    return float(np.sort(r)[-k:].mean())


def w1(a, b, n_quantiles=4000):
    u = (np.arange(n_quantiles) + 0.5) / n_quantiles
    return float(np.mean(np.abs(np.quantile(a, u) - np.quantile(b, u))))


def mean_acf(x, max_lag=24):
    z = x - x.mean()
    var = np.mean(z * z)
    return np.array([np.mean(z[:, k:] * z[:, :-k]) / var for k in range(1, max_lag + 1)])


def evaluate(gen, real, daytime, mean_increment):
    out = {}
    for name, m in (("raw", None), ("anom", mean_increment)):
        g, r = ramps(gen, daytime, m), ramps(real, daytime, m)
        out[f"Dramp_{name}"] = tail_w1(g, r)
        for q in (0.95, 0.99):
            p = int(q * 100)
            out[f"p{p}_{name}"] = float(np.quantile(g, q))
            out[f"p{p}_err_{name}"] = float(abs(np.quantile(g, q) - np.quantile(r, q)))
            out[f"cvar{p}_{name}"] = cvar(g, q)
    out["power_w1"] = w1(gen.ravel(), real.ravel())
    out["acf_err"] = float(np.mean(np.abs(mean_acf(gen) - mean_acf(real))))
    return out

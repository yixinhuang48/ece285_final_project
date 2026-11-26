from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

L = 96
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
DATE_FORMATS = {1: "%d-%m-%Y %H:%M", 2: "%Y-%m-%d %H:%M:%S"}

TRAIN_END = "2020-06-07"
VAL_END = "2020-06-12"

DAYTIME_THRESHOLD = 0.01


def load_windows(data_dir=DATA_DIR):
    powers, metas = [], []
    for plant, fmt in DATE_FORMATS.items():
        df = pd.read_csv(Path(data_dir) / f"Plant_{plant}_Generation_Data.csv")
        t = pd.to_datetime(df["DATE_TIME"], format=fmt)
        df["day"] = t.dt.strftime("%Y-%m-%d")
        df["i"] = t.dt.hour * 4 + t.dt.minute // 15
        wide = df.pivot(index=["day", "SOURCE_KEY"], columns="i", values="AC_POWER")
        wide = wide.reindex(columns=range(L)).dropna()
        meta = wide.index.to_frame(index=False).rename(columns={"SOURCE_KEY": "inverter"})
        meta["plant"] = plant
        powers.append(wide.to_numpy(np.float64))
        metas.append(meta)
    return np.concatenate(powers), pd.concat(metas, ignore_index=True)


def outage_mask(P, min_run=4, start=32, end=64):
    zero = P[:, start:end] == 0
    run = np.zeros(len(P), dtype=int)
    longest = np.zeros(len(P), dtype=int)
    for j in range(zero.shape[1]):
        run = np.where(zero[:, j], run + 1, 0)
        longest = np.maximum(longest, run)
    return longest >= min_run


@dataclass
class Dataset:
    x: dict
    meta: dict
    daytime: np.ndarray
    mean_increment: np.ndarray


def build_dataset(data_dir=DATA_DIR, drop_outages=False):
    P, meta = load_windows(data_dir)
    if drop_outages:
        keep = ~outage_mask(P)
        P, meta = P[keep], meta[keep].reset_index(drop=True)

    split = np.where(meta.day <= TRAIN_END, "train",
                     np.where(meta.day <= VAL_END, "val", "test"))
    meta["split"] = split

    is_train = split == "train"
    cap = pd.Series(P.max(1))[is_train].groupby(meta.inverter[is_train]).max()
    missing = set(meta.inverter) - set(cap.index)
    if missing:
        raise ValueError(f"inverters with no training window: {sorted(missing)}")
    C = meta.inverter.map(cap).to_numpy()[:, None]
    x = (2 * P / C - 1).astype(np.float32)

    train = x[is_train]
    mean_frac = (train.mean(0) + 1) / 2
    daytime = np.flatnonzero(mean_frac > DAYTIME_THRESHOLD)
    daytime = daytime[daytime < L - 1]
    mean_increment = (train[:, daytime + 1] - train[:, daytime]).mean(0)

    names = ("train", "val", "test")
    return Dataset(
        x={s: x[split == s] for s in names},
        meta={s: meta[split == s].reset_index(drop=True) for s in names},
        daytime=daytime,
        mean_increment=mean_increment,
    )

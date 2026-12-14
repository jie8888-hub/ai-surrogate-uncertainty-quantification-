#!/usr/bin/env python3
"""Part I - Data-efficiency experiment scaffold for the NCM compact model.

Core question (assignment): can a smarter sampling strategy reach the accuracy of
full-data training with far fewer training points?

Design (fair, controlled):
  * Load the large HSPICE dataset `n_iv_multi_config.csv` (~1.03M rows, 128 geometry
    configs).
  * Build a FIXED independent test set once: hold out a deterministic subset of whole
    *geometry configs* (unseen geometries) -> every strategy is evaluated on the SAME
    test rows (saved to fixed_split.json).
  * A fixed validation config subset (disjoint from test) is used for early stopping,
    so val is never part of the sampled training points.
  * For each sampling strategy x training budget, sample N points from the train pool,
    train the baseline MLP (same architecture/loss as `training.py`), evaluate on the
    fixed test set -> R2 / MAPE / MAE for y, gm, gds.
  * Aggregate to results.csv; `plot_data_efficiency.py` draws the comparison curves.

Sampling strategies:
  * random         - uniform random points.
  * device_grouped - sample whole IV curves (whole configs) -> keeps curve physics.
  * lhs_design     - device-level Latin-hypercube over the 7-D geometry design space.
  * stratified_bias- equal-count stratification over (vg, vd) bias grid.

Usage:
  python run_data_efficiency.py --quick
  python run_data_efficiency.py --budgets 2000 5000 20000 100000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error

# Reuse the exact baseline model / loss / feature definitions from the tutorial.
COMPACT_DIR = Path(os.environ.get("TUTORIAL_DIR",
                  r"d:\上交事项\AI-powered\Tutorial_NCM-CP-main")) / "Compact_Model"
sys.path.insert(0, str(COMPACT_DIR))
from training import (  # noqa: E402
    MLP_EDA,
    WeightedRMSLoss,
    GEOM_FEATURES,
    BIAS_FEATURES,
    INPUT_FEATURES,
    TARGET_COLUMNS,
    calculate_mape,
)

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = COMPACT_DIR / "n_iv_multi_config.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Hyper-parameters mirror `training.py`; batch/epochs tuned for a fast GPU sweep
# (larger batch reduces per-step Python/launch overhead on the tiny MLP).
MAX_EPOCHS = 40
PATIENCE = 12
MIN_EPOCHS = 8
LR = 0.0025
W_GM = 0.5
W_GDS = 0.5
BATCH = 2048
VAL_CAP = 4000  # cap validation points for fast early stopping (fixed subset)


def set_seeds(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- data
def load_data(csv_path: Path):
    print(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path)
    need = list(INPUT_FEATURES) + list(TARGET_COLUMNS) + ["vds", "vgs"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    mask = np.ones(len(df), dtype=bool)
    for c in need:
        mask &= df[c].notna().to_numpy() & np.isfinite(df[c].to_numpy(dtype=np.float64))
    df = df.loc[mask].reset_index(drop=True)
    print(f"  rows: {len(df)}")

    # integer device id per row (unique geometry configuration)
    geom = df[GEOM_FEATURES].to_numpy(dtype=np.float64)
    device_id, device_keys = pd.factorize(pd.MultiIndex.from_arrays(geom.T))
    df["_device"] = device_id
    n_dev = len(device_keys)
    print(f"  unique geometry configs (devices): {n_dev}")

    X = df[INPUT_FEATURES].to_numpy(dtype=np.float32)
    Y = df[TARGET_COLUMNS].to_numpy(dtype=np.float32)
    vds = df["vds"].to_numpy(dtype=np.float64)
    device = df["_device"].to_numpy()
    # device-level geometry (mean per config) for design-space sampling
    dev_geom = np.stack([geom[device == d].mean(0) for d in range(n_dev)])
    return dict(X=X, Y=Y, device=device, n_dev=n_dev, dev_geom=dev_geom,
               vgs=df["vgs"].to_numpy(), vds=vds, n_rows=len(df))


def make_fixed_split(data, test_frac=0.2, val_frac=0.1, seed=12345):
    rng = np.random.default_rng(seed)
    devs = np.arange(data["n_dev"])
    rng.shuffle(devs)
    n_test = max(1, int(round(test_frac * data["n_dev"])))
    test_devs = np.sort(devs[:n_test])
    rest = devs[n_test:]
    n_val = max(1, int(round(val_frac * len(rest))))
    val_devs = np.sort(rest[:n_val])
    train_devs = np.sort(rest[n_val:])

    dev = data["device"]
    test_idx = np.where(np.isin(dev, test_devs))[0]
    val_idx = np.where(np.isin(dev, val_devs))[0]
    train_pool_idx = np.where(np.isin(dev, train_devs))[0]
    split = dict(test_devs=test_devs, val_devs=val_devs, train_devs=train_devs)
    info = dict(n_test=int(test_idx.size), n_val=int(val_idx.size),
                n_train_pool=int(train_pool_idx.size),
                n_test_dev=int(test_devs.size), n_val_dev=int(val_devs.size),
                n_train_dev=int(train_devs.size))
    print(f"  fixed split -> {info}")
    return test_idx, val_idx, train_pool_idx, split, info


# ------------------------------------------------------------------- samplers
def sample_random(pool_idx, n, rng, data, **kw):
    n = min(n, pool_idx.size)
    return rng.choice(pool_idx, size=n, replace=False)


def _points_across_devices(pool_idx, n, chosen_devs, rng, data):
    """Sample exactly n points among the rows of the given devices."""
    dev = data["device"]
    cand = pool_idx[np.isin(dev[pool_idx], chosen_devs)]
    if cand.size <= n:
        return cand
    return rng.choice(cand, size=n, replace=False)


def sample_device_grouped(pool_idx, n, rng, data, per_dev=500, **kw):
    """Config-grouped: pick D=ceil(n/per_dev) random whole devices, then sample n
    points among their curves (budget-exact, but only D distinct geometries)."""
    dev = data["device"]
    pool_devs = np.unique(dev[pool_idx])
    D = int(min(len(pool_devs), max(1, math.ceil(n / per_dev))))
    chosen = rng.choice(pool_devs, size=D, replace=False)
    return _points_across_devices(pool_idx, n, chosen, rng, data)


def sample_lhs_design(pool_idx, n, rng, data, per_dev=500):
    """Design-space aware: choose D=ceil(n/per_dev) devices via Latin-hypercube over
    the 7-D geometry space (maximise coverage), then sample n points among them."""
    dev = data["device"]
    pool_devs = np.unique(dev[pool_idx])
    D = int(min(len(pool_devs), max(1, math.ceil(n / per_dev))))
    geom = data["dev_geom"][pool_devs]
    lo, hi = geom.min(0), geom.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    gnorm = (geom - lo) / span  # [0,1]^d per device
    d = gnorm.shape[1]
    u = (rng.permuted(np.tile(np.arange(D), (d, 1)), axis=1).T
         + rng.random((D, d))) / D  # (D, d) LHS points
    remaining = np.ones(len(pool_devs), dtype=bool)
    chosen = []
    for j in range(D):
        dist = np.linalg.norm(gnorm - u[j], axis=1)
        dist[~remaining] = np.inf
        best = int(np.argmin(dist))
        if not np.isfinite(dist[best]):
            break
        remaining[best] = False
        chosen.append(pool_devs[best])
    chosen = np.asarray(chosen)
    return _points_across_devices(pool_idx, n, chosen, rng, data)


def sample_stratified_bias(pool_idx, n, rng, data, n_vg=10, n_vd=10):
    """Equal-count stratification over (vg, vd) bins -> uniform bias coverage."""
    vg = data["vgs"][pool_idx]
    vd = data["vds"][pool_idx]
    # quantile edges -> robust to skewed bias grids
    vg_edges = np.quantile(vg, np.linspace(0, 1, n_vg + 1))
    vd_edges = np.quantile(vd, np.linspace(0, 1, n_vd + 1))
    vg_bin = np.clip(np.digitize(vg, vg_edges[1:-1]), 0, n_vg - 1)
    vd_bin = np.clip(np.digitize(vd, vd_edges[1:-1]), 0, n_vd - 1)
    cell = vg_bin * n_vd + vd_bin
    cells = np.unique(cell)
    # shuffle within each cell, then round-robin to n
    per = {c: rng.permutation(pool_idx[cell == c]) for c in cells}
    out, ptr = [], {c: 0 for c in cells}
    order = list(cells)
    rng.shuffle(order)
    n = min(n, pool_idx.size)
    while len(out) < n and order:
        alive = []
        for c in order:
            if ptr[c] < per[c].size:
                out.append(per[c][ptr[c]])
                ptr[c] += 1
                if len(out) >= n:
                    break
            if ptr[c] < per[c].size:
                alive.append(c)
        order = alive
    return np.asarray(out[:n])


SAMPLERS = {
    "random": sample_random,
    "device_grouped": sample_device_grouped,
    "lhs_design": sample_lhs_design,
    "stratified_bias": sample_stratified_bias,
}


# ---------------------------------------------------------------- train / eval
def train_and_eval(data, train_idx, val_idx, test_idx, seed):
    X, Y = data["X"], data["Y"]
    # cap validation to a fixed subset for fast, reproducible early stopping
    if len(val_idx) > VAL_CAP:
        val_idx = np.random.default_rng(123).choice(val_idx, VAL_CAP, replace=False)
    Xtr, Ytr = X[train_idx], Y[train_idx]
    Xva, Yva = X[val_idx], Y[val_idx]
    Xte, Yte = X[test_idx], Y[test_idx]

    sx = StandardScaler().fit(Xtr)
    sy = [StandardScaler().fit(Ytr[:, k:k + 1]) for k in range(3)]
    Xtr_s, Xva_s, Xte_s = sx.transform(Xtr), sx.transform(Xva), sx.transform(Xte)
    Ytr_s = np.hstack([sy[k].transform(Ytr[:, k:k + 1]) for k in range(3)])
    Yva_s = np.hstack([sy[k].transform(Yva[:, k:k + 1]) for k in range(3)])

    tr = DataLoader(TensorDataset(torch.FloatTensor(Xtr_s), torch.FloatTensor(Ytr_s)),
                    batch_size=min(BATCH, len(Xtr_s)), shuffle=True)
    va = DataLoader(TensorDataset(torch.FloatTensor(Xva_s), torch.FloatTensor(Yva_s)),
                    batch_size=min(BATCH, max(len(Xva_s), 1)), shuffle=False)

    set_seeds(seed)
    model = MLP_EDA(input_size=Xtr.shape[1], output_size=3).to(DEVICE)
    crit = WeightedRMSLoss(1.0, W_GM, W_GDS)  # weight_id=1.0 like baseline
    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                 patience=15, min_lr=1e-6)
    best, no_imp, best_state = float("inf"), 0, None
    for ep in range(MAX_EPOCHS):
        model.train()
        for bx, by in tr:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            loss, *_ = crit(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for bx, by in va:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                loss, *_ = crit(model(bx), by)
                vl += loss.item()
        vl /= max(len(va), 1)
        sched.step(vl)
        if vl < best - 0.0:
            best, no_imp = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        if (ep + 1) >= MIN_EPOCHS and no_imp >= PATIENCE:
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_s = model(torch.FloatTensor(Xte_s).to(DEVICE)).cpu().numpy()
    pred = np.hstack([sy[k].inverse_transform(pred_s[:, k:k + 1]) for k in range(3)])

    out = {}
    for k, name in enumerate(TARGET_COLUMNS):
        r2 = r2_score(Yte[:, k], pred[:, k])
        mae = mean_absolute_error(Yte[:, k], pred[:, k])
        out[f"{name}_r2"] = float(r2)
        out[f"{name}_mae"] = float(mae)
        out[f"{name}_mape"] = float(calculate_mape(Yte[:, k], pred[:, k]))
    return out


# ---------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description="Part I data-efficiency experiment")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--budgets", type=int, nargs="+",
                    default=[2000, 5000, 10000, 20000, 50000, 100000])
    ap.add_argument("--strategies", nargs="+", default=list(SAMPLERS.keys()))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "results.csv")
    ap.add_argument("--quick", action="store_true",
                    help="small budgets + 1 strategy-per-seed for a fast smoke run")
    args = ap.parse_args()
    if args.quick:
        args.budgets = [2000, 10000, 30000]

    print(f"Device: {DEVICE}")
    data = load_data(args.csv)
    test_idx, val_idx, pool_idx, split, info = make_fixed_split(data)
    # persist the fixed split for reproducibility
    (HERE / "fixed_split.json").write_text(json.dumps(
        {k: v.tolist() for k, v in split.items()} | info, indent=2))

    rng = np.random.default_rng(args.seed)
    rows = []
    # add a "full pool" reference row per strategy only once (all strategies share it)
    for strat in args.strategies:
        fn = SAMPLERS[strat]
        for n in args.budgets:
            t0 = time.time()
            tr_idx = fn(pool_idx, n, rng, data)
            tr_idx = np.asarray(tr_idx)
            n_dev = int(np.unique(data["device"][tr_idx]).size)
            m = train_and_eval(data, tr_idx, val_idx, test_idx, args.seed)
            dt = time.time() - t0
            row = dict(strategy=strat, budget=n, n_train=int(tr_idx.size),
                       n_train_dev=n_dev, seconds=round(dt, 1), **m)
            rows.append(row)
            print(f"[{strat:16s}] n={tr_idx.size:7d} dev={n_dev:4d} "
                  f"y_R2={m['y_r2']:.4f} gm_R2={m['gm_r2']:.4f} "
                  f"gds_R2={m['gds_r2']:.4f} ({dt:.0f}s)")
            pd.DataFrame(rows).to_csv(args.out, index=False)

    print(f"\nSaved: {args.out}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

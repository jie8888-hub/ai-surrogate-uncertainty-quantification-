#!/usr/bin/env python3
"""Part II - Improved Conformal Prediction on the frozen GNN TCAD surrogate.

Baseline (`standard_cp.py`) uses a *constant-width* interval from the absolute
residual on linear Id:  [Ihat - q, Ihat + q].  Because Id spans many orders of
magnitude, this is provably suboptimal (heteroscedastic / multiplicative error),
and the config-level calibration->test shift makes it *under-cover* on test.

This script keeps the frozen surrogate (NO retraining) and compares post-hoc CP
variants that are all calibrated on the SAME `final_calib` and evaluated on the
SAME `test` set:

  baseline            : constant absolute-residual width (reference)
  normalized_rel      : scale = Ihat            -> multiplicative intervals
  normalized_scale    : scale = local median |resid| vs log10(Ihat) bins
  mondrian            : per-bin absolute quantile (bins over log10(Ihat))
  norm_rel_mondrian   : per-bin quantile of the relative residual

Outputs:
  improved_cp_metrics.json     - coverage/width per method (calib + test)
  conditional_coverage.csv     - per-magnitude-bin coverage per method
  matched_coverage.csv         - oracle-matched (90% test) width comparison

Target coverage: 1 - alpha = 0.90.

Usage:
  python run_improved_cp.py --alpha 0.1
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

CP_DIR = Path(os.environ.get("TUTORIAL_DIR",
               r"d:\上交事项\AI-powered\Tutorial_NCM-CP-main")) / "CP_for_Surrogate_models"
HERE = Path(__file__).resolve().parent


def conformal_q(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64))
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return 0.0
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    return float(s[min(k, n) - 1])


def subset_idx(config_ids, keys):
    want = set(map(str, keys))
    cid = np.asarray([str(x) for x in config_ids])
    return np.where(np.isin(cid, list(want)))[0]


def summarize(i_true, lo, hi):
    cover = (i_true >= lo) & (i_true <= hi)
    width = hi - lo
    return dict(n=int(i_true.size), coverage=float(np.mean(cover)),
                mean_width=float(np.mean(width)), median_width=float(np.median(width)))


def interval_const(ihat, q):
    return np.maximum(ihat - q, 0.0), ihat + q


def interval_scaled(ihat, sigma, q):
    lo = np.maximum(ihat - q * sigma, 0.0)
    hi = ihat + q * sigma
    return lo, hi


def binning(cal_log, n_bins):
    edges = np.quantile(cal_log, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    return edges


def apply_bins(x_log, edges):
    b = np.digitize(x_log, edges[1:-1])
    return np.clip(b, 0, len(edges) - 2)


def per_bin_stat(stat_fn, r, bin_ca, n_bins, global_default):
    """Return per-bin statistic (fallback = global_default for empty bins)."""
    vals = np.full(n_bins, global_default, dtype=np.float64)
    for b in range(n_bins):
        m = bin_ca == b
        if m.any():
            vals[b] = stat_fn(r[m])
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, default=CP_DIR / "gnn_pack.pt")
    ap.add_argument("--split", type=Path, default=CP_DIR / "split_config_local_n_iv.json")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--n-bins", type=int, default=20)
    ap.add_argument("--out", type=Path, default=HERE / "improved_cp_metrics.json")
    args = ap.parse_args()
    target = 1.0 - args.alpha

    pack = torch.load(args.pack, map_location="cpu", weights_only=False)
    loc = json.loads(Path(args.split).read_text())
    cid = np.asarray([str(x) for x in pack["config_id"]])
    I = np.power(10.0, np.asarray(pack["y"], dtype=np.float64))
    Ihat = np.power(10.0, np.asarray(pack["yhat"], dtype=np.float64))

    ca = subset_idx(cid, loc["final_calib"])
    te = subset_idx(cid, loc["test"])
    eps = 1e-12

    I_ca, H_ca = I[ca], Ihat[ca]
    I_te, H_te = I[te], Ihat[te]
    r_ca = np.abs(I_ca - H_ca)
    r_te = np.abs(I_te - H_te)
    log_ca, log_te = np.log10(np.maximum(H_ca, eps)), np.log10(np.maximum(H_te, eps))

    bins = binning(log_ca, args.n_bins)
    n_bins = len(bins) - 1
    bin_ca = apply_bins(log_ca, bins)
    bin_te = apply_bins(log_te, bins)

    # local scale (median |resid| per magnitude bin, calibrated on final_calib)
    scale_bin = per_bin_stat(np.median, r_ca, bin_ca, n_bins, np.median(r_ca))
    scale_bin = np.maximum(scale_bin, eps)
    sig_ca = scale_bin[bin_ca]
    sig_te = scale_bin[bin_te]

    methods = {}

    # 1) baseline: constant absolute width
    q = conformal_q(r_ca, args.alpha)
    methods["baseline"] = dict(
        calib=summarize(I_ca, *interval_const(H_ca, q)),
        test=summarize(I_te, *interval_const(H_te, q)),
        info=dict(q=q),
    )

    # 2) normalized relative: sigma = Ihat
    s = r_ca / np.maximum(H_ca, eps)
    qn = conformal_q(s, args.alpha)
    methods["normalized_rel"] = dict(
        calib=summarize(I_ca, *interval_scaled(H_ca, H_ca, qn)),
        test=summarize(I_te, *interval_scaled(H_te, H_te, qn)),
        info=dict(q_norm=qn),
    )

    # 3) normalized local scale
    sc = r_ca / sig_ca
    qs = conformal_q(sc, args.alpha)
    methods["normalized_scale"] = dict(
        calib=summarize(I_ca, *interval_scaled(H_ca, sig_ca, qs)),
        test=summarize(I_te, *interval_scaled(H_te, sig_te, qs)),
        info=dict(q_norm=qs, scale_bin=scale_bin.tolist()),
    )

    # 4) mondrian: per-bin absolute quantile
    q_bin = per_bin_stat(lambda v: conformal_q(v, args.alpha), r_ca, bin_ca, n_bins, q)
    methods["mondrian"] = dict(
        calib=summarize(I_ca, *(np.maximum(H_ca - q_bin[bin_ca], 0), H_ca + q_bin[bin_ca])),
        test=summarize(I_te, *(np.maximum(H_te - q_bin[bin_te], 0), H_te + q_bin[bin_te])),
        info=dict(q_bin=q_bin.tolist()),
    )

    # 5) mondrian on relative residual
    rel = r_ca / np.maximum(H_ca, eps)
    qr_bin = per_bin_stat(lambda v: conformal_q(v, args.alpha), rel, bin_ca, n_bins,
                          qn)
    lo_ca = np.maximum(H_ca - qr_bin[bin_ca] * H_ca, 0)
    lo_te = np.maximum(H_te - qr_bin[bin_te] * H_te, 0)
    methods["norm_rel_mondrian"] = dict(
        calib=summarize(I_ca, lo_ca, H_ca + qr_bin[bin_ca] * H_ca),
        test=summarize(I_te, lo_te, H_te + qr_bin[bin_te] * H_te),
        info=dict(q_bin=qr_bin.tolist()),
    )

    # ---------------- conditional coverage per magnitude bin (on test) ----------
    cond_rows = []
    edges_test = np.quantile(log_te, np.linspace(0, 1, 11))
    tb = apply_bins(log_te, edges_test)
    for b in range(len(edges_test) - 1):
        m = tb == b
        if not m.any():
            continue
        row = dict(bin=b, ihat_lo=float(10 ** edges_test[b]),
                   ihat_hi=float(10 ** edges_test[b + 1]), n=int(m.sum()))
        for name, meth in methods.items():
            # recompute per method interval on test and this bin
            if name == "baseline":
                lo, hi = interval_const(H_te, q)
            elif name == "normalized_rel":
                lo, hi = interval_scaled(H_te, H_te, qn)
            elif name == "normalized_scale":
                lo, hi = interval_scaled(H_te, sig_te, qs)
            elif name == "mondrian":
                lo = np.maximum(H_te - q_bin[bin_te], 0); hi = H_te + q_bin[bin_te]
            else:
                lo = np.maximum(H_te - qr_bin[bin_te] * H_te, 0)
                hi = H_te + qr_bin[bin_te] * H_te
            cov = np.mean((I_te[m] >= lo[m]) & (I_te[m] <= hi[m]))
            row[name] = float(cov)
        cond_rows.append(row)

    # ---------------- oracle-matched coverage (90% test) width comparison -------
    def make_eval(name):
        if name == "baseline":
            return lambda g: interval_const(H_te, g * q)
        if name == "normalized_rel":
            return lambda g: interval_scaled(H_te, H_te, g * qn)
        if name == "normalized_scale":
            return lambda g: interval_scaled(H_te, sig_te, g * qs)
        if name == "mondrian":
            return lambda g: (np.maximum(H_te - g * q_bin[bin_te], 0),
                              H_te + g * q_bin[bin_te])
        return lambda g: (np.maximum(H_te - g * qr_bin[bin_te] * H_te, 0),
                          H_te + g * qr_bin[bin_te] * H_te)

    matched = []
    for name in methods:
        ev = make_eval(name)
        lo_g, hi_g = 0.1, 20.0
        # bisection on scale gamma so test coverage ~= target
        best = None
        for _ in range(60):
            g = 0.5 * (lo_g + hi_g)
            lo, hi = ev(g)
            cov = np.mean((I_te >= lo) & (I_te <= hi))
            if cov < target:
                lo_g = g
            else:
                hi_g = g
            best = (g, cov, lo, hi)
        g, cov, lo, hi = best
        s = summarize(I_te, lo, hi)
        matched.append(dict(method=name, gamma=float(g), test_coverage=float(cov),
                            mean_width=s["mean_width"], median_width=s["median_width"]))

    out = {
        "alpha": args.alpha, "target_coverage": target,
        "n_bins": int(n_bins), "n_calib": int(ca.size), "n_test": int(te.size),
        "methods": methods,
        "note": "All methods calibrated on final_calib, evaluated on test. "
                "matched_coverage.csv scales intervals so test coverage == 90% "
                "(oracle analysis) to compare widths at identical coverage.",
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    import csv
    with open(HERE / "conditional_coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cond_rows[0].keys()))
        w.writeheader(); w.writerows(cond_rows)
    with open(HERE / "matched_coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(matched[0].keys()))
        w.writeheader(); w.writerows(matched)

    # console summary
    print(f"alpha={args.alpha}  n_calib={ca.size}  n_test={te.size}  target={target:.2f}\n")
    print(f"{'method':20s} {'calib_cov':>9s} {'test_cov':>9s} {'test_meanW':>12s} {'test_medW':>12s}")
    for name, m in methods.items():
        print(f"{name:20s} {m['calib']['coverage']:9.4f} {m['test']['coverage']:9.4f} "
              f"{m['test']['mean_width']:12.3e} {m['test']['median_width']:12.3e}")
    print("\nMatched-coverage (test coverage -> 90%) width comparison:")
    print(f"{'method':20s} {'gamma':>7s} {'test_cov':>9s} {'mean_width':>12s}")
    for r in matched:
        print(f"{r['method']:20s} {r['gamma']:7.3f} {r['test_coverage']:9.4f} "
              f"{r['mean_width']:12.3e}")
    print(f"\nwrote {args.out}, conditional_coverage.csv, matched_coverage.csv")


if __name__ == "__main__":
    main()

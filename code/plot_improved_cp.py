#!/usr/bin/env python3
"""Plot Part II improved-CP results.

Produces:
  fig_conditional_coverage.png : per-magnitude-bin coverage (baseline vs improved)
  fig_width_comparison.png     : interval width at matched 90% test coverage
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    meta = json.loads((HERE / "improved_cp_metrics.json").read_text())
    target = meta["target_coverage"]
    cond = pd.read_csv(HERE / "conditional_coverage.csv")
    matched = pd.read_csv(HERE / "matched_coverage.csv")

    cmap = plt.get_cmap("tab10")

    # ---------------- conditional coverage ----------------
    fig, ax = plt.subplots(figsize=(9, 5))
    methods = [m for m in meta["methods"].keys()]
    x = np.arange(len(cond))
    for i, m in enumerate(methods):
        ax.plot(x, cond[m], marker="o", ms=4, color=cmap(i % 10), label=m)
    ax.axhline(target, ls="--", color="k", lw=1, label=f"target {target:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{row.ihat_lo:.1e}\n{row.ihat_hi:.1e}" for row in cond.itertuples()],
                       fontsize=7)
    ax.set_xlabel("predicted Id magnitude bin (Ihat)")
    ax.set_ylabel("empirical coverage (test)")
    ax.set_title("Part II - Conditional coverage across Id magnitude\n"
                 "(flat near 0.90 = better conditional calibration)")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = HERE / "fig_conditional_coverage.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)

    # ---------------- width at matched 90% coverage ----------------
    mw = matched.set_index("method")["mean_width"]
    base = mw.get("baseline", mw.min())
    order = [m for m in methods if m in mw.index]
    reduction = [100.0 * (1.0 - mw[m] / base) for m in order]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(order, reduction, color=[cmap(methods.index(m) % 10) for m in order])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("mean interval-width reduction vs baseline [%]")
    ax.set_title("Part II - Interval width at identical 90% test coverage\n"
                 "(higher = narrower intervals for the same reliability)")
    for b, r in zip(bars, reduction):
        ax.text(b.get_x() + b.get_width() / 2, r, f"{r:+.1f}%",
                ha="center", va="bottom" if r >= 0 else "top", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out2 = HERE / "fig_width_comparison.png"
    fig.savefig(out2, dpi=150)
    print("wrote", out2)


if __name__ == "__main__":
    main()

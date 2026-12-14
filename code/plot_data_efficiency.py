#!/usr/bin/env python3
"""Plot Part I data-efficiency results (results.csv -> figures).

Produces:
  fig_part1_r2_vs_n.png   : test R2 (y/gm/gds) vs number of training points, per strategy
  fig_part1_mape_vs_n.png : test MAPE(y) vs number of training points, per strategy
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=HERE / "results.csv")
    args = ap.parse_args()
    df = pd.read_csv(args.csv)

    strategies = list(df["strategy"].unique())
    cmap = plt.get_cmap("tab10")

    # ---- R2 figure: 1x3 ----
    targets = [("y", "y = ln(Id/Vds)"), ("gm", "gm"), ("gds", "gds")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    for ax, (t, title) in zip(axes, targets):
        for i, s in enumerate(strategies):
            d = df[df.strategy == s].sort_values("n_train")
            ax.plot(d["n_train"], d[f"{t}_r2"], marker="o", ms=4,
                    color=cmap(i % 10), label=s)
        ax.set_xscale("log")
        ax.set_xlabel("training points")
        ax.set_title(f"Test R$^2$ - {title}")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("R$^2$")
    axes[0].legend(fontsize=8)
    fig.suptitle("Part I - Data efficiency: accuracy vs training-set size "
                 "(same fixed test set)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out1 = HERE / "fig_part1_r2_vs_n.png"
    fig.savefig(out1, dpi=150)
    print("wrote", out1)

    # ---- MAPE figure ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, s in enumerate(strategies):
        d = df[df.strategy == s].sort_values("n_train")
        ax.plot(d["n_train"], d["y_mape"], marker="o", ms=4,
                color=cmap(i % 10), label=s)
    ax.set_xscale("log")
    ax.set_xlabel("training points")
    ax.set_ylabel("Test MAPE(y) [%]")
    ax.set_title("Part I - Data efficiency: MAPE(y) vs training-set size")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out2 = HERE / "fig_part1_mape_vs_n.png"
    fig.savefig(out2, dpi=150)
    print("wrote", out2)


if __name__ == "__main__":
    main()

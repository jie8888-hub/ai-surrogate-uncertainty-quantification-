#!/usr/bin/env python3
"""Part I (1) Data understanding & visualization.

Reads the base example set (n_iv.csv, single geometry, has y/gm/gds) and the large
multi-config set (n_iv_multi_config.csv, 128 geometry configs), and produces the
data-analysis figures + a summary JSON:

  fig_data_overview.png      : distributions of log10(Id), y, gm, gds
  fig_feature_correlation.png: correlation heat-map of input features + targets
  fig_iv_curves.png          : Id-Vg transfer curves for several devices
  fig_design_space.png       : 128-config design space (2-D projections)
  data_summary.json          : compact statistics quoted in the report
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TUTORIAL = Path(os.environ.get("TUTORIAL_DIR",
                r"d:\上交事项\AI-powered\Tutorial_NCM-CP-main"))
DATA_DIR = TUTORIAL / "Compact_Model"
BASE_CSV = DATA_DIR / "n_iv.csv"
MULTI_CSV = DATA_DIR / "n_iv_multi_config.csv"
HERE = Path(__file__).resolve().parent

GEOM = ["l", "nns", "eot", "tns", "wns", "log_nbody_div10", "log_nsd_div10"]
BIAS = ["vg", "vd", "vs", "vb"]
FEATS = GEOM + BIAS
TARGETS = ["y", "gm", "gds"]


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(BASE_CSV)
    print("n_iv.csv:", df.shape)
    summary = {
        "n_iv_shape": list(df.shape),
        "n_iv_rows": int(len(df)),
        "n_unique_devices": int(df.groupby(GEOM).ngroups),
        "nan_total": int(df.isna().sum().sum()),
        "y_range": [float(df.y.min()), float(df.y.max())],
        "id_range": [float(df.id.min()), float(df.id.max())],
        "vds_min": float(df.vds.min()),
        "vds_max": float(df.vds.max()),
        "gm_range": [float(df.gm.min()), float(df.gm.max())],
        "gds_range": [float(df.gds.min()), float(df.gds.max())],
    }
    if MULTI_CSV.exists():
        # only read geometry columns + id for the (large) multi-config set
        m = pd.read_csv(MULTI_CSV, usecols=GEOM + ["id", "vds", "vg"])
        summary["multi_rows"] = int(len(m))
        summary["multi_n_configs"] = int(m.groupby(GEOM).ngroups)
        print("n_iv_multi_config.csv configs:", summary["multi_n_configs"])
    else:
        m = df
        summary["multi_rows"] = int(len(df))
        summary["multi_n_configs"] = summary["n_unique_devices"]

    (HERE / "data_summary.json").write_text(json.dumps(summary, indent=2))

    # ---- fig 1: overview distributions ----
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    log_id = np.log10(df["id"].clip(lower=1e-30))
    axes[0, 0].hist(log_id, bins=80, color="#3b7dd8")
    axes[0, 0].set_title(f"log10(Id)  [{log_id.min():.1f}, {log_id.max():.1f}]")
    axes[0, 1].hist(df["y"], bins=80, color="#d8723b")
    axes[0, 1].set_title("y = ln(Id/Vds)")
    axes[1, 0].hist(np.log10(df["gm"].clip(lower=1e-30)), bins=80, color="#3bb37d")
    axes[1, 0].set_title("log10(gm) [S]")
    axes[1, 1].hist(np.log10(df["gds"].clip(lower=1e-30)), bins=80, color="#b33b9b")
    axes[1, 1].set_title("log10(gds) [S]")
    for ax in axes.ravel():
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Data overview - n_iv.csv  (rows={len(df):,}, devices={summary['n_unique_devices']})",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(HERE / "fig_data_overview.png", dpi=150)
    print("wrote fig_data_overview.png")

    # ---- fig 2: correlation heatmap (inputs + targets) ----
    cols = FEATS + TARGETS
    corr = df[cols].corr(method="pearson").values
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=8)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                    fontsize=6, color="black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Feature / target Pearson correlation - n_iv.csv")
    fig.tight_layout()
    fig.savefig(HERE / "fig_feature_correlation.png", dpi=150)
    print("wrote fig_feature_correlation.png")

    # ---- fig 3: IV transfer curves for several devices ----
    fig, ax = plt.subplots(figsize=(8, 5))
    devsel = df.groupby(GEOM).ngroups
    # pick whatever grouping exists in n_iv.csv (may be 1 geometry): group by nbody/nsd variety
    grp_cols = ["log_nbody_div10", "log_nsd_div10"]
    groups = list(df.groupby(grp_cols))
    import itertools
    for (gval, gdf) in list(groups)[:8]:
        gdf = gdf[gdf["vds"].abs() < gdf["vds"].abs().median() * 1.1 + 1e-12]
        gdf = gdf.sort_values("vg")
        ax.plot(gdf["vg"], np.log10(gdf["id"].clip(lower=1e-30)), marker=".", ms=2,
                label=f"nbody={gval[0]:.1f},nsd={gval[1]:.1f}")
    ax.set_xlabel("Vg [V]")
    ax.set_ylabel("log10(Id) [A]")
    ax.set_title("Transfer curves Id-Vg (several devices, fixed Vds)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "fig_iv_curves.png", dpi=150)
    print("wrote fig_iv_curves.png")

    # ---- fig 4: design space of 128 configs (2-D projections) ----
    cfg = m.groupby(GEOM).size().reset_index()[GEOM]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(cfg["l"], cfg["eot"], s=25, c="#3b7dd8")
    axes[0].set_xlabel("L_g [m]"); axes[0].set_ylabel("EOT [m]")
    axes[0].set_title(f"Design space: Lg vs EOT ({len(cfg)} configs)")
    axes[1].scatter(cfg["tns"], cfg["wns"], s=25, c="#d8723b")
    axes[1].set_xlabel("T_ns [m]"); axes[1].set_ylabel("W_ns [m]")
    axes[1].set_title("Design space: Tns vs Wns")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.suptitle("Geometry configuration space (n_iv_multi_config.csv)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(HERE / "fig_design_space.png", dpi=150)
    print("wrote fig_design_space.png")

    print("\nsummary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

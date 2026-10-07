"""Plot ground-truth vs predicted points on the floor plan, connected by an
arrow per query — makes a systematic offset (same direction, same magnitude
across many queries) visible at a glance, which a single error-colored dot
(fig_spatial in plot_localization_results.py) cannot show on its own.

Usage:
    py plot_gt_vs_predicted.py --floor floor5 --per-query benchmark_results/localization_final/floor5_megaloc_superpoint_accel_per_query.csv
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", required=True)
    ap.add_argument("--per-query", required=True, help="path to a *_per_query.csv from evaluate_localization.py")
    ap.add_argument("--m-per-px", type=float, default=0.181)
    ap.add_argument("--outdir", default=str(BASE / "benchmark_results" / "gt_vs_predicted"))
    ap.add_argument("--label-filter", default=None, help="only plot image_path containing this substring")
    args = ap.parse_args()

    n = "".join(c for c in args.floor if c.isdigit())
    plan_path = BASE / "map" / f"floor{n}.jpg"

    with open(args.per_query, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if args.label_filter:
        rows = [r for r in rows if args.label_filter in r["image_path"]]

    ok = [r for r in rows if r["success"] == "True" and r["pred_x"]]
    bad = [r for r in rows if not (r["success"] == "True" and r["pred_x"])]

    fig, ax = plt.subplots(figsize=(6.4, 7.2))
    if plan_path.exists():
        ax.imshow(plt.imread(plan_path), alpha=0.55, cmap="gray")

    for r in ok:
        gx, gy = float(r["gt_x"]), float(r["gt_y"])
        px, py = float(r["pred_x"]), float(r["pred_y"])
        err_m = float(r["error_px"]) * args.m_per_px
        ax.annotate("", xy=(px, py), xytext=(gx, gy),
                    arrowprops=dict(arrowstyle="->", color="#c1571a", lw=1.3, alpha=0.85, shrinkA=0, shrinkB=0),
                    zorder=3)

    if ok:
        ax.scatter([float(r["gt_x"]) for r in ok], [float(r["gt_y"]) for r in ok],
                   c="#2a78d6", s=46, edgecolors="white", linewidths=0.8, zorder=4, label="ground truth")
        ax.scatter([float(r["pred_x"]) for r in ok], [float(r["pred_y"]) for r in ok],
                   c="#c1571a", s=30, marker="^", edgecolors="white", linewidths=0.6, zorder=5, label="predicted")
    if bad:
        ax.scatter([float(r["gt_x"]) for r in bad], [float(r["gt_y"]) for r in bad],
                   marker="X", s=90, c="#b13030", edgecolors="white", linewidths=0.9,
                   zorder=6, label=f"failed ({len(bad)})")

    cfg_name = Path(args.per_query).stem.replace("_per_query", "")
    ax.set_title(f"GT → predicted — {cfg_name}", fontsize=10, loc="left")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.label_filter}" if args.label_filter else ""
    out = outdir / f"{cfg_name}{suffix}.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}  ({len(ok)} ok, {len(bad)} failed plotted)")


if __name__ == "__main__":
    main()

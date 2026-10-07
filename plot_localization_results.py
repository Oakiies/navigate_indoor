"""Publication figures from evaluate_localization.py output.

    py plot_localization_results.py --floor floor5 --scale-px-per-m 33.134

Produces, into benchmark_results/localization/figures/:
  fig_cdf            error CDF per configuration   (the standard localization plot)
  fig_spatial        GT points on the floor plan, coloured by error, x = failed
  fig_direction      forward vs backward, paired by point_group
  fig_pareto         accuracy vs latency
  fig_recall         recall at distance thresholds
Vector PDF + PNG are written for each.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "benchmark_results" / "localization"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 300, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
})
PALETTE = ["#2f6fed", "#e8710a", "#12a594", "#d6409f", "#7b61ff", "#c2410c"]


def save(fig, name, outdir):
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.pdf / .png")


def load_runs(floor, scale, results=None):
    results = results or RESULTS
    summary = json.loads((results / f"{floor}_summary.json").read_text(encoding="utf-8"))
    runs = []
    for s in summary:
        rows = []
        with (results / s["per_query_file"]).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                r["success"] = str(r["success"]).lower() == "true"
                r["error_px"] = float(r["error_px"]) if r["error_px"] not in ("", None) else None
                r["error_m"] = r["error_px"] / scale if r["error_px"] is not None else None
                r["time_s"] = float(r["time_s"])
                r["gt_x"], r["gt_y"] = float(r["gt_x"]), float(r["gt_y"])
                rows.append(r)
        runs.append({"label": f"{s['retrieval']}+{s['matching']}", "summary": s, "rows": rows})
    runs.sort(key=lambda r: r["summary"]["median_error_px"])
    return runs


def fig_cdf(runs, outdir, scale):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for i, run in enumerate(runs):
        errs = sorted(r["error_m"] for r in run["rows"] if r["success"])
        n_total = len(run["rows"])
        if not errs:
            continue
        # Fraction of ALL queries — failures stay counted, so the curve tops out
        # below 1.0 when localization failed rather than silently dropping them.
        y = np.arange(1, len(errs) + 1) / n_total
        ax.step([0] + errs, [0] + list(y), where="post", lw=1.8,
                color=PALETTE[i % len(PALETTE)], label=run["label"])
    ax.set_xlabel("position error (m)")
    ax.set_ylabel("fraction of queries")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(left=0)
    ax.axhline(1.0, color="k", lw=0.6, ls=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Cumulative position error", fontsize=10, loc="left")
    save(fig, "fig_cdf", outdir)


def fig_recall(runs, outdir, scale):
    ths_m = [0.15, 0.3, 0.5, 1.0, 2.0]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    w = 0.8 / len(runs)
    xs = np.arange(len(ths_m))
    for i, run in enumerate(runs):
        n = len(run["rows"])
        vals = [sum(1 for r in run["rows"] if r["success"] and r["error_m"] <= t) / n for t in ths_m]
        ax.bar(xs + i * w - 0.4 + w / 2, vals, w, label=run["label"], color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(xs, [f"≤{t} m" for t in ths_m])
    ax.set_ylabel("fraction of queries")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Recall at distance thresholds", fontsize=10, loc="left")
    save(fig, "fig_recall", outdir)


def fig_spatial(runs, outdir, floor, scale):
    best = runs[0]
    n = "".join(c for c in floor if c.isdigit())
    plan_path = BASE / "map" / f"floor{n}.jpg"
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    if plan_path.exists():
        ax.imshow(plt.imread(plan_path), alpha=0.55, cmap="gray")
    ok = [r for r in best["rows"] if r["success"]]
    bad = [r for r in best["rows"] if not r["success"]]
    if ok:
        sc = ax.scatter([r["gt_x"] for r in ok], [r["gt_y"] for r in ok],
                        c=[r["error_m"] for r in ok], cmap="viridis_r", s=52,
                        edgecolors="white", linewidths=0.7, zorder=3)
        cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
        cb.set_label("position error (m)")
    if bad:
        ax.scatter([r["gt_x"] for r in bad], [r["gt_y"] for r in bad],
                   marker="X", s=80, c="#ff2d55", edgecolors="white",
                   linewidths=0.8, zorder=4, label=f"failed ({len(bad)})")
        ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"Error by location — {best['label']}", fontsize=10, loc="left")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    save(fig, "fig_spatial", outdir)


def fig_direction(runs, outdir, scale):
    """Forward vs backward at the SAME physical spot (point_group), which is why
    the labelling tool forces both to share exact coordinates."""
    best = runs[0]
    by_group = defaultdict(dict)
    for r in best["rows"]:
        if r["point_group"]:
            by_group[r["point_group"]].setdefault(r["direction"], []).append(r)

    pairs = []
    for g, dirs in by_group.items():
        if "forward" in dirs and "backward" in dirs:
            f = [x["error_m"] for x in dirs["forward"] if x["success"]]
            b = [x["error_m"] for x in dirs["backward"] if x["success"]]
            if f and b:
                pairs.append((g, float(np.mean(f)), float(np.mean(b))))
    pairs.sort()

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    ax = axes[0]
    groups = {"forward": [], "backward": []}
    for r in best["rows"]:
        if r["success"] and r["direction"] in groups:
            groups[r["direction"]].append(r["error_m"])
    data = [groups["forward"], groups["backward"]]
    bp = ax.boxplot(data, labels=["forward (outbound)", "backward (return)"], widths=0.5,
                    patch_artist=True, medianprops=dict(color="black"))
    for patch, c in zip(bp["boxes"], ["#12a594", "#2f6fed"]):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    for i, vals in enumerate(data, 1):
        ax.scatter(np.random.normal(i, 0.045, len(vals)), vals, s=16, color="k", alpha=0.5, zorder=3)
    ax.set_ylabel("position error (m)")
    ax.set_title("Error by traversal direction", fontsize=10, loc="left")

    ax = axes[1]
    if pairs:
        for _, f, b in pairs:
            ax.plot([0, 1], [f, b], color="#8b93a3", lw=1, alpha=0.8, zorder=2)
        ax.scatter([0] * len(pairs), [p[1] for p in pairs], s=34, color="#12a594", zorder=3)
        ax.scatter([1] * len(pairs), [p[2] for p in pairs], s=34, color="#2f6fed", zorder=3)
        d = np.array([p[2] - p[1] for p in pairs])
        ax.set_title(f"Paired by spot (n={len(pairs)}), mean Δ={d.mean():+.2f} m", fontsize=10, loc="left")
    else:
        ax.text(0.5, 0.5, "no complete forward/backward pairs", ha="center", transform=ax.transAxes)
    ax.set_xticks([0, 1], ["forward", "backward"]); ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("position error (m)")
    fig.tight_layout()
    save(fig, "fig_direction", outdir)


def fig_pareto(runs, outdir, scale):
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for i, run in enumerate(runs):
        s = run["summary"]
        ax.scatter(s["median_time_s"] * 1000, s["median_error_px"] / scale, s=95,
                   color=PALETTE[i % len(PALETTE)], zorder=3)
        ax.annotate(run["label"], (s["median_time_s"] * 1000, s["median_error_px"] / scale),
                    textcoords="offset points", xytext=(7, 5), fontsize=8)
    ax.set_xlabel("median latency per query (ms)")
    ax.set_ylabel("median position error (m)")
    ax.set_title("Accuracy vs latency", fontsize=10, loc="left")
    save(fig, "fig_pareto", outdir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", default="floor5")
    ap.add_argument("--scale-px-per-m", type=float, default=None)
    ap.add_argument("--m-per-px", type=float, default=None,
                    help="metres per pixel — the same scale the other way round (e.g. 0.181)")
    ap.add_argument("--results-dir", default=None,
                    help=f"directory holding <floor>_summary.json (default: {RESULTS})")
    args = ap.parse_args()

    scale = args.scale_px_per_m
    if args.m_per_px:
        if scale:
            raise SystemExit("give either --scale-px-per-m or --m-per-px, not both")
        scale = 1.0 / args.m_per_px
    if not scale:
        raise SystemExit("one of --scale-px-per-m or --m-per-px is required")
    args.scale_px_per_m = scale

    results = Path(args.results_dir) if args.results_dir else RESULTS
    # One directory per floor: the figure names are fixed, so plotting several
    # floors into a shared directory silently leaves only the last one.
    outdir = results / "figures" / args.floor
    outdir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.floor, args.scale_px_per_m, results)
    print(f"{len(runs)} configuration(s); writing to {outdir}")

    fig_cdf(runs, outdir, args.scale_px_per_m)
    fig_recall(runs, outdir, args.scale_px_per_m)
    fig_spatial(runs, outdir, args.floor, args.scale_px_per_m)
    fig_direction(runs, outdir, args.scale_px_per_m)
    if len(runs) > 1:
        fig_pareto(runs, outdir, args.scale_px_per_m)


if __name__ == "__main__":
    main()

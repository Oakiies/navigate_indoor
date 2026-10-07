"""Score the localization engine against hand-labelled ground truth.

Runs every requested (retrieval x matching) configuration over the labelled
query images and reports position error in floor-plan pixels — the same space
the localizer's own output lives in, so no coordinate conversion is involved.

Ground truth comes from the Label tab in visualize/ (see
visualize/test_queries/README.md for the schema).

    py evaluate_localization.py --floor floor5
    py evaluate_localization.py --floor floor5 --retrieval megaloc --matching superpoint

    # every floor on the production stack, R@X in metres, per-floor timing
    py evaluate_localization.py --accel --matching superpoint --m-per-px 0.181 \
        --floor floor1 --floor floor2 --floor floor3 --floor floor4 --floor floor5

    # N-candidate ablation: retrieval Recall@N needs top_k >= max(N), so ask for
    # top_k=20 once and read off Recall@1/5/10 from the same run
    py evaluate_localization.py --accel --matching superpoint --retrieval megaloc \
        --m-per-px 0.181 --floor floor5 --top-k 20

    # sweep top_k itself to find the accuracy/latency sweet spot around the
    # production default (NAV_ACCEL_TOPK=4)
    for %k in (1 2 4 6 10 20) do py evaluate_localization.py --accel --matching superpoint ^
        --retrieval megaloc --m-per-px 0.181 --floor floor5 --top-k %k --outdir results\topk_%k
"""
import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

# The Label tool's per-floor JSON files are the source of truth. The root CSV is
# only a compatibility export for older evaluators and can lag behind after a
# label edit. Keep the old path as a last-resort fallback for archived runs.
DEFAULT_GT = BASE.parent / "visualize" / "data" / "test-queries"
LEGACY_GT = BASE.parent / "visualize" / "test_queries"
RECALL_THRESHOLDS_PX = [5, 10, 20, 30, 50]
# R@X in metres — the unit the result is actually judged in. Needs a scale, so
# these only appear when --m-per-px / --scale-px-per-m is given.
RECALL_THRESHOLDS_M = [0.25, 0.5, 1.0, 2.0, 5.0]
# Retrieval Recall@N: "was the true place among the top-N candidates at all",
# independent of whether matching/PnP later succeeded. N values match the
# 1/5/10 triple standard in VPR papers (NetVLAD, CosPlace, MegaLoc).
RETRIEVAL_RECALL_N = [1, 5, 10]
RETRIEVAL_RECALL_THRESHOLDS_M = [1.0, 2.0]


def find_ground_truth(explicit, floor_id):
    """Resolve the current per-floor Label export used by the evaluator.

    The JSON file is preferred because it is the Label tool's primary store;
    ``ground_truth.csv`` is a synchronized compatibility copy and is retained
    only as a fallback for older datasets.
    """
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates += [
        DEFAULT_GT / "ground_truth.csv",
        DEFAULT_GT / f"label_{floor_id}" / "ground_truth.csv",
        DEFAULT_GT / f"label_{floor_id}" / f"ground_truth_{floor_id}.json",
        LEGACY_GT / "ground_truth.csv",
        LEGACY_GT / f"label_{floor_id}" / "ground_truth.csv",
    ]
    # Prefer the per-floor JSON source over the compatibility CSV whenever both
    # are present. An explicit path remains an intentional override.
    if not explicit:
        candidates = [
            DEFAULT_GT / f"label_{floor_id}" / f"ground_truth_{floor_id}.json",
            *candidates,
        ]
    for c in candidates:
        if c.exists():
            return c
    raise SystemExit(f"ground truth not found; looked in: {[str(c) for c in candidates]}")


def load_ground_truth(path, floor_id):
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        source_rows = payload.get("labels", []) if isinstance(payload, dict) else []
        rows = [dict(r) for r in source_rows if r.get("floor_id") == floor_id]
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("floor_id") == floor_id]
    for r in rows:
        if not r.get("label_id") or not r.get("image_path"):
            raise SystemExit(f"invalid ground truth row in {path}: label_id/image_path is missing")
        r["x"] = float(r["x_px"])
        r["y"] = float(r["y_px"])
    return rows


def ground_truth_fingerprint(path):
    """Return provenance metadata so results cannot be mistaken for a newer label set."""
    raw = path.read_bytes()
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "mtime_ns": stat.st_mtime_ns,
        "size_bytes": stat.st_size,
    }


def floor_paths(building_cfg, floor_id):
    cfg = next((f for f in building_cfg["floors"] if f["id"] == floor_id), None)
    if cfg is None:
        raise SystemExit(f"floor {floor_id} not in config/building.json")
    n = "".join(ch for ch in floor_id if ch.isdigit())
    return {
        "data_dir": BASE / cfg["data_dir"],
        "floor_plan_path": BASE / cfg["map_image"],
        "json_map_path": BASE / cfg["graph_json"],
        "floor_number": n,
    }


def percentile(values, q):
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(records, scale_px_per_m=None, recall_m=None, retrieval_recall_n=None):
    n = len(records)
    ok = [r for r in records if r["success"]]
    errs = [r["error_px"] for r in ok]
    times = [r["time_s"] for r in records]

    def stage_median(key):
        vals = [r[key] for r in records if key in r]
        return statistics.median(vals) if vals else float("nan")

    out = {
        "num_queries": n,
        "num_success": len(ok),
        "success_rate": len(ok) / n if n else 0.0,
        "median_error_px": statistics.median(errs) if errs else float("nan"),
        "mean_error_px": statistics.mean(errs) if errs else float("nan"),
        "p75_error_px": percentile(errs, 0.75),
        "p90_error_px": percentile(errs, 0.90),
        "max_error_px": max(errs) if errs else float("nan"),
        "median_time_s": statistics.median(times) if times else float("nan"),
        "mean_time_s": statistics.mean(times) if times else float("nan"),
        "p90_time_s": percentile(times, 0.90),
        # The first query pays CUDA/TensorRT warm-up; kept separate so it can't
        # be mistaken for steady-state latency.
        "first_query_time_s": times[0] if times else float("nan"),
        "total_time_s": sum(times),
        "median_inliers": statistics.median([r["num_inliers"] for r in ok]) if ok else 0,
        # Per-stage breakdown (median across all queries, not just successes —
        # a stage that runs and then fails still spent that time).
        "median_feature_extract_s": stage_median("feature_extract_s"),
        "median_global_descriptor_s": stage_median("global_descriptor_s"),
        "median_retrieval_s": stage_median("retrieval_s"),
        "median_matching_s": stage_median("matching_s"),
        "median_pnp_s": stage_median("pnp_s"),
    }
    # Recall counts a query only if it both succeeded and landed within the
    # threshold — failures must not be silently excluded.
    for t in RECALL_THRESHOLDS_PX:
        out[f"recall@{t}px"] = sum(1 for r in ok if r["error_px"] <= t) / n if n else 0.0
    if scale_px_per_m:
        for key in ("median_error_px", "mean_error_px", "p75_error_px", "p90_error_px", "max_error_px"):
            out[key.replace("_px", "_m")] = out[key] / scale_px_per_m
        for t in (recall_m or RECALL_THRESHOLDS_M):
            limit_px = t * scale_px_per_m
            out[f"recall@{t:g}m"] = sum(1 for r in ok if r["error_px"] <= limit_px) / n if n else 0.0

    # Retrieval Recall@N: was the true place in the top-N candidates at all,
    # regardless of whether matching/PnP later succeeded. Only meaningful with
    # a scale (thresholds are in metres) and when candidates were logged.
    if scale_px_per_m and any(k.startswith("retrieval_hit_top") for r in records for k in r):
        for n_val in (retrieval_recall_n or RETRIEVAL_RECALL_N):
            for m in RETRIEVAL_RECALL_THRESHOLDS_M:
                col = f"retrieval_hit_top{n_val}_{m:g}m"
                hits = [r[col] for r in records if col in r]
                if hits:
                    out[f"retrieval_recall@{n_val}@{m:g}m"] = sum(hits) / len(hits)
    return out


def describe_stack(loc):
    """What actually ended up wired in — accel components fall back silently, so
    the report must state the real matcher/retriever, not the requested one."""
    matcher = type(getattr(loc, "superglue_matcher", None)).__name__ or "none"
    retriever = type(getattr(loc, "retrieval_model", None)).__name__ or "none"
    return matcher, retriever


def preseed_onnx_megaloc():
    """Put the ONNX MegaLoc session into the retrieval-model cache up front.

    Localizer.__init__ eagerly loads the *torch* MegaLoc (a 915 MB HuggingFace
    download) and only afterwards does accel swap in the ONNX session that
    replaces it — so the torch weights are paid for and thrown away. Seeding the
    cache first yields the identical runtime stack without that load.
    """
    from core.localizer import _RETRIEVAL_MODEL_CACHE
    from poc_megaloc_onnx.onnx_megaloc import OnnxMegaLoc
    onnx_path = BASE / "poc_megaloc_onnx" / "megaloc_fp16.onnx"
    if not onnx_path.exists():
        print(f"  !! {onnx_path} missing; falling back to torch MegaLoc")
        return False
    model = OnnxMegaLoc(str(onnx_path))
    if not getattr(model, "on_cuda", False):
        # On CPU the ONNX session is far slower than torch-on-GPU; accel itself
        # declines the swap in that case, so mirror that decision here.
        print("  !! ONNX MegaLoc is on CPU; not seeding (accel would decline too)")
        return False
    _RETRIEVAL_MODEL_CACHE["megaloc"] = model
    print("  seeded retrieval cache with ONNX MegaLoc (fp16, CUDA)")
    return True


def run_config(floor_id, paths, gt_rows, image_root, retrieval_mode, matching_mode,
               accel=False, top_k=None, retrieval_recall_n=None, scale_px_per_m=None):
    from core.localizer import Localizer
    import core.localization as loc_module   # 'loc' below is the Localizer instance

    if accel and retrieval_mode == "megaloc":
        preseed_onnx_megaloc()

    loc = Localizer(
        floor_id=floor_id,
        data_dir=paths["data_dir"],
        floor_plan_path=paths["floor_plan_path"],
        json_map_path=paths["json_map_path"],
        matching_mode=matching_mode,
        retrieval_mode=retrieval_mode,
    )
    if accel:
        from services.accel import accelerate_localizer
        accelerate_localizer(loc)   # pins top_k to NAV_ACCEL_TOPK — override applies after

    import localization_config as lc
    if top_k:
        lc.LOCALIZATION_PARAMS['top_k'] = top_k
    effective_top_k = lc.LOCALIZATION_PARAMS['top_k']
    retrieval_recall_n = sorted(retrieval_recall_n or RETRIEVAL_RECALL_N)
    unreachable_n = [n for n in retrieval_recall_n if n > effective_top_k]
    if unreachable_n:
        print(f"  !! retrieval_recall@{unreachable_n} needs top_k>={max(unreachable_n)}, "
              f"but top_k={effective_top_k} — those columns will read as 0% for this config")

    # debug_mode only packages numbers localize_image already computes (per-stage
    # timing, ranked retrieval candidates) — no extra model calls, so always safe.
    loc.debug_mode = True

    effective_matching = loc.matching_mode
    if effective_matching != matching_mode:
        print(f"  (fell back to matching={effective_matching})")
    # Retrieval falls back just as silently: a failed model load swaps in NetVLAD,
    # and a descriptor-dimension mismatch disables global retrieval outright. Both
    # must reach the summary, or a row labelled 'salad8192' may be neither SALAD
    # nor even global retrieval.
    effective_retrieval = loc.retrieval_mode
    if effective_retrieval != retrieval_mode:
        print(f"  !! FELL BACK to retrieval={effective_retrieval} (asked for {retrieval_mode})")
    retrieval_active = getattr(loc, 'retrieval_model', None) is not None
    if not retrieval_active:
        print("  !! global retrieval DISABLED — this row is not a VPR comparison")
    matcher_cls, retriever_cls = describe_stack(loc)
    print(f"  ACTUAL STACK -> matcher={matcher_cls} retriever={retriever_cls} "
          f"top_k={__import__('localization_config').LOCALIZATION_PARAMS['top_k']}")

    records = []
    for i, gt in enumerate(gt_rows, 1):
        img = image_root / gt["image_path"]
        if not img.exists():
            print(f"  !! missing image {img}")
            continue
        t0 = time.perf_counter()
        try:
            result, xy = loc.localize(img)
        except Exception as e:                      # keep going; a crash on one frame is a data point
            print(f"  !! {gt['image_path']} raised {type(e).__name__}: {e}")
            result, xy = {"success": False}, None
        dt = time.perf_counter() - t0

        success = bool(result.get("success")) and xy is not None
        err = ((xy[0] - gt["x"]) ** 2 + (xy[1] - gt["y"]) ** 2) ** 0.5 if success else None

        timing = result.get("timing") or {}
        record = {
            "label_id": gt["label_id"],
            "image_path": gt["image_path"],
            "test_id": gt.get("test_id", ""),
            "room": gt.get("room", ""),
            "direction": gt.get("direction", ""),
            "point_group": gt.get("point_group", ""),
            "gt_x": gt["x"], "gt_y": gt["y"],
            "pred_x": float(xy[0]) if success else "",
            "pred_y": float(xy[1]) if success else "",
            "error_px": err if err is not None else "",
            "success": success,
            "num_inliers": int(result.get("num_inliers") or 0),
            "num_matches": int(result.get("num_matches") or 0),
            "matched_keyframe": result.get("matched_keyframe", ""),
            "time_s": dt,
            "feature_extract_s": float(timing.get("feature_extract", 0.0)),
            "global_descriptor_s": float(timing.get("global_descriptor", 0.0)) + float(timing.get("pca", 0.0)),
            "retrieval_s": float(timing.get("retrieval_initial", 0.0)) + float(timing.get("retrieval_fallback", 0.0)),
            "matching_s": float(timing.get("matching", 0.0)),
            "pnp_s": float(timing.get("pnp", 0.0)),
        }

        # Retrieval Recall@N: is the true place among the top-N candidates at
        # all, regardless of whether matching/PnP later succeeded. Candidates
        # are ranked best-first, so top-N is just the first N of the list.
        if scale_px_per_m:
            candidates = ((result.get("debug_info") or {}).get("retrieved_keyframes")) or []
            gt_xy = np.array([gt["x"], gt["y"]], dtype=np.float64)
            db_poses = getattr(loc, "database", {}).get("poses")
            for n_val in retrieval_recall_n:
                for m in RETRIEVAL_RECALL_THRESHOLDS_M:
                    thresh_px = m * scale_px_per_m
                    hit = False
                    if db_poses is not None:
                        for c in candidates[:n_val]:
                            pos = db_poses[c["index"]].get("position")
                            if pos is None:
                                continue
                            proj = loc_module.project_to_floor_plan(pos, loc.H_matrix, loc.floor_config)
                            if proj is None:
                                continue
                            if float(np.hypot(proj[0] - gt_xy[0], proj[1] - gt_xy[1])) <= thresh_px:
                                hit = True
                                break
                    record[f"retrieval_hit_top{n_val}_{m:g}m"] = hit
        records.append(record)
        if i % 10 == 0:
            print(f"  {i}/{len(gt_rows)} ...")
    return records, effective_matching, effective_retrieval, retrieval_active


def main():
    # The Windows console here is cp874; printing non-Latin-1 punctuation would
    # abort the run after the work is already done. Never let output encoding
    # kill a completed evaluation.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", action="append", default=None,
                    help="floor1 ... floor6 (repeatable; default: floor5)")
    ap.add_argument("--ground-truth", default=None)
    ap.add_argument("--retrieval", action="append", default=None,
                    help="netvlad | cosplace | megaloc | salad8192 | mixvpr4096 | mixvpr512 "
                         "(repeatable; default: netvlad, cosplace, megaloc)")
    ap.add_argument("--matching", action="append", default=None,
                    help="orb | superpoint (repeatable; default: both)")
    ap.add_argument("--scale-px-per-m", type=float, default=None,
                    help="floor plan pixels per metre; enables error and R@X in metres")
    ap.add_argument("--m-per-px", type=float, default=None,
                    help="metres per floor-plan pixel — the same scale the other way "
                         "round (e.g. 0.181), since that is how it is usually measured")
    ap.add_argument("--recall-m", type=float, action="append", default=None,
                    help=f"R@X thresholds in metres (repeatable; default: {RECALL_THRESHOLDS_M})")
    ap.add_argument("--outdir", default=str(BASE / "benchmark_results" / "localization"))
    ap.add_argument("--accel", action="store_true",
                    help="run the production NAV_ACCEL stack: SuperPoint+LightGlue, "
                         "ONNX MegaLoc, top_k=ACCEL_TOP_K")
    ap.add_argument("--top-k", type=int, default=None,
                    help="override retrieval candidate count for an N-ablation study "
                         "(applied after --accel, which otherwise pins it to NAV_ACCEL_TOPK)")
    ap.add_argument("--retrieval-recall-n", type=int, action="append", default=None,
                    help="candidate-list depths for retrieval Recall@N — needs top_k at "
                         f"least this large (repeatable; default {RETRIEVAL_RECALL_N})")
    args = ap.parse_args()
    if args.accel:
        import os
        os.environ['NAV_ACCEL'] = '1'   # config.ACCEL_MODE is evaluated at import

    floors = args.floor or ["floor5"]
    retrievals = args.retrieval or ["netvlad", "cosplace", "megaloc"]
    matchings = args.matching or ["orb", "superpoint"]
    recall_m = sorted(args.recall_m) if args.recall_m else RECALL_THRESHOLDS_M
    retrieval_recall_n = sorted(args.retrieval_recall_n) if args.retrieval_recall_n else RETRIEVAL_RECALL_N

    scale = args.scale_px_per_m
    if args.m_per_px:
        if args.m_per_px <= 0:
            raise SystemExit("--m-per-px must be > 0")
        if scale:
            raise SystemExit("give either --scale-px-per-m or --m-per-px, not both")
        scale = 1.0 / args.m_per_px
    if scale:
        print(f"scale        : {scale:.4f} px/m  ({1/scale:.4f} m/px)")

    building = json.loads((BASE / "config" / "building.json").read_text(encoding="utf-8"))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest_path = outdir / "ground_truth_manifest.json"
    try:
        ground_truth_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        ground_truth_manifest = {"schema_version": 1, "sources": {}}
    all_summaries = []

    for floor_id in floors:
        paths = floor_paths(building, floor_id)
        gt_path = find_ground_truth(args.ground_truth, floor_id)
        gt_rows = load_ground_truth(gt_path, floor_id)
        if not gt_rows:
            print(f"\n!! no ground-truth rows for {floor_id} in {gt_path}; skipping")
            continue

        gt_fingerprint = ground_truth_fingerprint(gt_path)
        gt_fingerprint.update({"floor_id": floor_id, "row_count": len(gt_rows)})
        ground_truth_manifest["sources"][floor_id] = gt_fingerprint
        manifest_path.write_text(
            json.dumps(ground_truth_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        image_root = gt_path.parent if (gt_path.parent / gt_rows[0]["image_path"]).exists() \
            else DEFAULT_GT / f"label_{floor_id}"
        print(f"\n########## {floor_id} ##########")
        print(f"ground truth : {gt_path}  ({len(gt_rows)} queries)")
        print(f"ground truth sha256: {gt_fingerprint['sha256']}")
        print(f"images       : {image_root}")
        print(f"floor plan   : {paths['floor_plan_path']}")

        summaries = []
        for rm in retrievals:
            for mm in matchings:
                print(f"\n=== {floor_id} retrieval={rm} matching={mm} ===")
                t_config = time.perf_counter()
                try:
                    records, eff_mm, eff_rm, ret_ok = run_config(
                        floor_id, paths, gt_rows, image_root, rm, mm, accel=args.accel,
                        top_k=args.top_k, retrieval_recall_n=retrieval_recall_n,
                        scale_px_per_m=scale)
                except Exception as e:
                    print(f"  !! config failed: {type(e).__name__}: {e}")
                    continue
                if not records:
                    continue

                tag = f"{eff_rm}_{eff_mm}" + ("_accel" if args.accel else "")
                per_query = outdir / f"{floor_id}_{tag}_per_query.csv"
                with per_query.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                    w.writeheader()
                    w.writerows(records)

                s = summarize(records, scale, recall_m, retrieval_recall_n)
                s.update({"floor_id": floor_id,
                          "retrieval": eff_rm,          # what actually ran
                          "retrieval_requested": rm,
                          "retrieval_active": ret_ok,
                          "matching": eff_mm + ("+lightglue" if args.accel else "+superglue"),
                          "wall_time_s": time.perf_counter() - t_config,
                          "ground_truth_file": gt_fingerprint["path"],
                          "ground_truth_sha256": gt_fingerprint["sha256"],
                          "per_query_file": per_query.name})
                summaries.append(s)
                print(f"  success {s['num_success']}/{s['num_queries']} "
                      f"({s['success_rate']*100:.1f}%) | median err {s['median_error_px']:.1f} px "
                      f"| median {s['median_time_s']*1000:.0f} ms")
        if not summaries:
            continue
        write_summary(outdir / f"{floor_id}_summary", summaries, recall_m if scale else None)
        all_summaries += summaries

    if not all_summaries:
        raise SystemExit("no configuration produced results")

    if len(floors) > 1:
        write_summary(outdir / "all_floors_summary", all_summaries, recall_m if scale else None)
        print(f"\nwrote {outdir / 'all_floors_summary.csv'}")

    print("\n" + "=" * 96)
    hdr = f"{'floor':8s} {'retrieval':10s} {'match':22s} {'succ%':>6s} {'med px':>7s} {'p90 px':>7s}"
    if scale:
        hdr += f" {'med m':>6s}" + "".join(f" {'R@' + f'{t:g}m':>8s}" for t in recall_m)
        hdr += "".join(f" {'rR@' + str(n_val):>8s}" for n_val in retrieval_recall_n)
    hdr += f" {'med ms':>7s} {'p90 ms':>7s}"
    print(hdr)
    for s in sorted(all_summaries, key=lambda r: (r["floor_id"], r["median_error_px"])):
        line = (f"{s['floor_id']:8s} {s['retrieval']:10s} {s['matching']:22s} "
                f"{s['success_rate']*100:6.1f} {s['median_error_px']:7.1f} {s['p90_error_px']:7.1f}")
        if scale:
            line += f" {s['median_error_m']:6.2f}"
            line += "".join(f" {s[f'recall@{t:g}m']*100:7.1f}%" for t in recall_m)
            # Retrieval Recall@N at the larger threshold — the console line is
            # already wide; the full N x threshold grid lives in the CSV/JSON.
            line += "".join(
                f" {s.get(f'retrieval_recall@{n_val}@{RETRIEVAL_RECALL_THRESHOLDS_M[-1]:g}m', float('nan'))*100:7.1f}%"
                for n_val in retrieval_recall_n
            )
        line += f" {s['median_time_s']*1000:7.0f} {s['p90_time_s']*1000:7.0f}"
        print(line)


def write_summary(stem, summaries, recall_m):
    """One summary pair (.csv/.json) per floor, plus a combined one for the run."""
    cols = ["floor_id", "retrieval", "matching", "num_queries", "num_success", "success_rate",
            "median_error_px", "mean_error_px", "p75_error_px", "p90_error_px", "max_error_px"]
    if recall_m:
        cols += ["median_error_m", "mean_error_m", "p75_error_m", "p90_error_m", "max_error_m"]
        cols += [f"recall@{t:g}m" for t in recall_m]
    cols += [f"recall@{t}px" for t in RECALL_THRESHOLDS_PX]
    cols += ["median_inliers", "median_time_s", "mean_time_s", "p90_time_s",
             "first_query_time_s", "total_time_s", "wall_time_s",
             "median_feature_extract_s", "median_global_descriptor_s",
             "median_retrieval_s", "median_matching_s", "median_pnp_s",
             "retrieval_requested", "retrieval_active", "per_query_file"]
    # retrieval_recall@N@Xm columns vary by --retrieval-recall-n, so they are
    # not named explicitly here — this catches them along with anything else.
    cols += [c for c in summaries[0] if c not in cols]
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(summaries)
    stem.with_suffix(".json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

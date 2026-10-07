"""What image format/quality/resolution should the mobile client send?

Simulates the real data path: encode (what the phone would do) -> raw bytes
(what crosses the network) -> decode (what the server sees) -> localize().
Reports encoded size vs the resulting pose accuracy, so the trade-off is
measured on the actual pipeline, not assumed.

One Localizer instance is loaded once and reused across every config (unlike
evaluate_localization.py, which reloads per retrieval/matching combo) — only
the query encoding changes here, so this stays fast.

Usage:
    py poc_client_server_sim/image_format_ablation.py --floor floor5
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
import evaluate_localization as ev  # noqa: E402

CONFIGS = [
    # label,          ext,      cv2 params,                                scale
    ("png_lossless_100",  ".png",  [],                                          1.0),
    ("jpeg_q90_100",      ".jpg",  [cv2.IMWRITE_JPEG_QUALITY, 90],              1.0),
    ("jpeg_q70_100",      ".jpg",  [cv2.IMWRITE_JPEG_QUALITY, 70],              1.0),
    ("jpeg_q50_100",      ".jpg",  [cv2.IMWRITE_JPEG_QUALITY, 50],              1.0),
    ("webp_q80_100",      ".webp", [cv2.IMWRITE_WEBP_QUALITY, 80],              1.0),
    ("webp_q50_100",      ".webp", [cv2.IMWRITE_WEBP_QUALITY, 50],              1.0),
    ("jpeg_q85_75pct",    ".jpg",  [cv2.IMWRITE_JPEG_QUALITY, 85],              0.75),
    ("jpeg_q85_50pct",    ".jpg",  [cv2.IMWRITE_JPEG_QUALITY, 85],              0.50),
    ("jpeg_q85_25pct",    ".jpg",  [cv2.IMWRITE_JPEG_QUALITY, 85],              0.25),
    # 25% never broke anything in the first pass — push further to find where it
    # actually fails, so the resolution recommendation is grounded in a real
    # breaking point rather than "we didn't push hard enough."
    ("jpeg_q85_15pct",    ".jpg",  [cv2.IMWRITE_JPEG_QUALITY, 85],              0.15),
    ("jpeg_q85_10pct",    ".jpg",  [cv2.IMWRITE_JPEG_QUALITY, 85],              0.10),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", default="floor5")
    ap.add_argument("--m-per-px", type=float, default=0.181)
    ap.add_argument("--outdir", default=str(BASE / "benchmark_results" / "image_format_ablation"))
    args = ap.parse_args()
    scale_px_per_m = 1.0 / args.m_per_px

    import os
    os.environ["NAV_ACCEL"] = "1"

    building = json.loads((BASE / "config" / "building.json").read_text(encoding="utf-8"))
    cfg = next(f for f in building["floors"] if f["id"] == args.floor)
    gt_path = ev.find_ground_truth(None, args.floor)
    gt_rows = ev.load_ground_truth(gt_path, args.floor)
    image_root = gt_path.parent if (gt_path.parent / gt_rows[0]["image_path"]).exists() \
        else ev.DEFAULT_GT / f"label_{args.floor}"
    print(f"{args.floor}: {len(gt_rows)} queries, images at {image_root}")

    from core.localizer import _RETRIEVAL_MODEL_CACHE, Localizer
    from services.accel import accelerate_localizer

    onnx_path = BASE / "poc_megaloc_onnx" / "megaloc_fp16.onnx"
    if onnx_path.exists():
        from poc_megaloc_onnx.onnx_megaloc import OnnxMegaLoc
        model = OnnxMegaLoc(str(onnx_path))
        if getattr(model, "on_cuda", False):
            _RETRIEVAL_MODEL_CACHE["megaloc"] = model
            print("Seeded ONNX MegaLoc (skips the HuggingFace download that stalls on this network).")

    loc = Localizer(
        floor_id=args.floor,
        data_dir=BASE / cfg["data_dir"],
        floor_plan_path=BASE / cfg["map_image"],
        json_map_path=BASE / cfg["graph_json"],
        matching_mode="superpoint",
        retrieval_mode="megaloc",
    )
    accelerate_localizer(loc)
    print("Localizer ready — reused across every format/resolution config below.\n")

    # Load + decode every source image once; each config just re-encodes from this.
    sources = []
    for gt in gt_rows:
        img_path = image_root / gt["image_path"]
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  !! could not read {img_path}")
            continue
        sources.append((gt, img))

    outdir = Path(args.outdir) / args.floor
    outdir.mkdir(parents=True, exist_ok=True)
    summaries = []

    for label, ext, params, scale in CONFIGS:
        print(f"=== {label} ===")
        records = []
        for gt, img in sources:
            work = img
            if scale != 1.0:
                h, w = img.shape[:2]
                work = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)

            ok, buf = cv2.imencode(ext, work, params)
            if not ok:
                print(f"  !! encode failed for {gt['image_path']}")
                continue
            size_bytes = len(buf)
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)  # what the server actually receives

            t0 = time.perf_counter()
            try:
                result, xy = loc.localize(decoded)
            except Exception as e:
                print(f"  !! {gt['image_path']} raised {type(e).__name__}: {e}")
                result, xy = {"success": False}, None
            dt = time.perf_counter() - t0

            success = bool(result.get("success")) and xy is not None
            err = ((xy[0] - gt["x"]) ** 2 + (xy[1] - gt["y"]) ** 2) ** 0.5 if success else None
            records.append({
                "image_path": gt["image_path"], "size_bytes": size_bytes,
                "error_px": err if err is not None else "", "success": success,
                "num_inliers": int(result.get("num_inliers") or 0), "time_s": dt,
            })

        n = len(records)
        ok_rows = [r for r in records if r["success"]]
        errs = [r["error_px"] for r in ok_rows]
        sizes = [r["size_bytes"] for r in records]
        times = [r["time_s"] for r in records]
        s = {
            "config": label, "ext": ext, "scale": scale, "n": n,
            "success_rate": len(ok_rows) / n if n else 0.0,
            "median_size_kb": statistics.median(sizes) / 1024,
            "median_error_px": statistics.median(errs) if errs else float("nan"),
            "median_error_m": (statistics.median(errs) / scale_px_per_m) if errs else float("nan"),
            "p90_error_m": (sorted(errs)[int(len(errs) * 0.9)] / scale_px_per_m) if errs else float("nan"),
            "median_time_s": statistics.median(times) if times else float("nan"),
        }
        summaries.append(s)
        print(f"  succ {s['success_rate']*100:.1f}% | size {s['median_size_kb']:.1f} KB | "
              f"med err {s['median_error_m']:.2f} m | med time {s['median_time_s']*1000:.0f} ms")

        with (outdir / f"{label}_per_query.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            w.writeheader()
            w.writerows(records)

    with (outdir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)
    (outdir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    baseline = next(s for s in summaries if s["config"] == "png_lossless_100")
    print(f"\n{'config':20s} {'size KB':>9s} {'succ%':>7s} {'med m':>7s} {'p90 m':>7s} {'ms':>6s}  vs-lossless-err")
    for s in summaries:
        derr = s["median_error_m"] - baseline["median_error_m"]
        print(f"{s['config']:20s} {s['median_size_kb']:9.1f} {s['success_rate']*100:7.1f} "
              f"{s['median_error_m']:7.2f} {s['p90_error_m']:7.2f} {s['median_time_s']*1000:6.0f}  {derr:+.3f} m")

    print(f"\nwrote {outdir}")


if __name__ == "__main__":
    main()

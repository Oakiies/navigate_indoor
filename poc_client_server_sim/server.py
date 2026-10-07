"""Minimal 'edge server' for the client-server latency/resource simulation.

Wraps the same production Localizer stack (SuperPoint+LightGlue+MegaLoc,
--accel, top_k=4) behind an HTTP endpoint, so the client benchmark exercises
the exact code path evaluate_localization.py measures locally — the only new
variable is HTTP transport (request parsing, multipart upload, JSON response).

Usage:
    py poc_client_server_sim/server.py --floor floor5 --port 8600

Endpoints:
    POST /localize      multipart file field 'image' -> pose + server-side timing
    GET  /resource_stats -> CPU/GPU/memory samples collected since startup
    POST /resource_stats/reset -> clear the sample buffer (call before a client run)
"""
import argparse
import io
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

app = Flask(__name__)
LOC = None  # set in main()

# ---------------------------------------------------------------------------
# Resource sampler — background thread, independent of request handling so
# idle-vs-busy periods both show up (matters for reading CPU/GPU load honestly).
# ---------------------------------------------------------------------------
_samples = []
_samples_lock = threading.Lock()
_stop_sampler = threading.Event()


def _sampler_loop(interval_s: float):
    import psutil
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)  # prime the counter (first call is always 0.0)

    gpu_ok = False
    try:
        import pynvml
        pynvml.nvmlInit()
        gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_ok = True
    except Exception as exc:
        print(f"  !! GPU sampling unavailable: {exc}")

    while not _stop_sampler.is_set():
        t = time.time()
        cpu_pct = proc.cpu_percent(interval=None)
        mem_rss_mb = proc.memory_info().rss / 1e6
        row = {"t": t, "cpu_pct": cpu_pct, "mem_rss_mb": mem_rss_mb}
        if gpu_ok:
            import pynvml
            util = pynvml.nvmlDeviceGetUtilizationRates(gpu_handle)
            meminfo = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle)
            row["gpu_util_pct"] = util.gpu
            row["gpu_mem_mb"] = meminfo.used / 1e6
        with _samples_lock:
            _samples.append(row)
        _stop_sampler.wait(interval_s)


@app.route("/resource_stats", methods=["GET"])
def resource_stats():
    with _samples_lock:
        return jsonify(list(_samples))


@app.route("/resource_stats/reset", methods=["POST"])
def resource_stats_reset():
    with _samples_lock:
        _samples.clear()
    return jsonify({"ok": True})


@app.route("/localize", methods=["POST"])
def localize():
    if "image" not in request.files:
        return jsonify({"error": "no 'image' file field in request"}), 400
    raw = request.files["image"].read()

    t_recv = time.perf_counter()
    import cv2
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "could not decode image"}), 400

    result, xy = LOC.localize(img)
    t_done = time.perf_counter()

    resp = {
        "success": bool(result.get("success")) and xy is not None,
        "pred_x": float(xy[0]) if xy is not None else None,
        "pred_y": float(xy[1]) if xy is not None else None,
        "num_inliers": int(result.get("num_inliers") or 0),
        "num_matches": int(result.get("num_matches") or 0),
        "server_time_s": t_done - t_recv,   # decode + localize, server-side wall clock
        "timing": result.get("timing") or {},
        "payload_bytes": len(raw),
    }
    return jsonify(resp)


def main():
    global LOC
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", default="floor5")
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--sample-interval", type=float, default=0.2)
    args = ap.parse_args()

    os.environ["NAV_ACCEL"] = "1"

    import json
    building = json.loads((BASE / "config" / "building.json").read_text(encoding="utf-8"))
    cfg = next(f for f in building["floors"] if f["id"] == args.floor)
    n = "".join(ch for ch in args.floor if ch.isdigit())

    from core.localizer import _RETRIEVAL_MODEL_CACHE
    from core.localizer import Localizer
    from services.accel import accelerate_localizer

    # Localizer.__init__ eagerly loads torch MegaLoc (915MB HuggingFace download,
    # observed to stall indefinitely on this network) before accel swaps in the
    # local ONNX session — seed the cache first so that download never happens.
    onnx_path = BASE / "poc_megaloc_onnx" / "megaloc_fp16.onnx"
    if onnx_path.exists():
        from poc_megaloc_onnx.onnx_megaloc import OnnxMegaLoc
        model = OnnxMegaLoc(str(onnx_path))
        if getattr(model, "on_cuda", False):
            _RETRIEVAL_MODEL_CACHE["megaloc"] = model
            print("Seeded retrieval cache with ONNX MegaLoc (fp16, CUDA) — skipping HF download.")

    print(f"Loading Localizer for {args.floor} (production stack: accel, superpoint, megaloc)...")
    LOC = Localizer(
        floor_id=args.floor,
        data_dir=BASE / cfg["data_dir"],
        floor_plan_path=BASE / cfg["map_image"],
        json_map_path=BASE / cfg["graph_json"],
        matching_mode="superpoint",
        retrieval_mode="megaloc",
    )
    accelerate_localizer(LOC)
    print("Server stack ready.")

    t = threading.Thread(target=_sampler_loop, args=(args.sample_interval,), daemon=True)
    t.start()

    app.run(host="127.0.0.1", port=args.port, threaded=False)


if __name__ == "__main__":
    main()

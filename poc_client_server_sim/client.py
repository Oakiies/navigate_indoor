"""Client side of the client-server simulation — sends the real ground-truth
JPEGs to server.py over loopback HTTP and times the round trip.

Localhost means no real network delay or bandwidth cap; what this measures is
the overhead a network hop would ADD on top of (HTTP parsing, multipart
encode/decode, JSON serialize) — report it as that, not as WAN latency.

Usage:
    py poc_client_server_sim/server.py --floor floor5          (separate process)
    py poc_client_server_sim/client.py  --floor floor5 --port 8600
"""
import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE))
import evaluate_localization as ev  # reuse the exact GT/image-root resolution logic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", default="floor5")
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--outdir", default=str(BASE / "benchmark_results" / "client_server_sim"))
    args = ap.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    gt_path = ev.find_ground_truth(None, args.floor)
    gt_rows = ev.load_ground_truth(gt_path, args.floor)
    image_root = gt_path.parent if (gt_path.parent / gt_rows[0]["image_path"]).exists() \
        else ev.DEFAULT_GT / f"label_{args.floor}"
    print(f"{args.floor}: {len(gt_rows)} queries, images at {image_root}")

    requests.post(f"{base_url}/resource_stats/reset", timeout=5)

    records = []
    for i, gt in enumerate(gt_rows, 1):
        img_path = image_root / gt["image_path"]
        if not img_path.exists():
            print(f"  !! missing {img_path}")
            continue
        raw = img_path.read_bytes()

        t0 = time.perf_counter()
        try:
            resp = requests.post(
                f"{base_url}/localize",
                files={"image": (img_path.name, raw, "image/jpeg")},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"  !! {gt['image_path']} request failed: {type(e).__name__}: {e}")
            continue
        t1 = time.perf_counter()

        client_rtt_s = t1 - t0
        server_time_s = data.get("server_time_s", 0.0)
        records.append({
            "image_path": gt["image_path"],
            "payload_bytes": data.get("payload_bytes", len(raw)),
            "client_rtt_s": client_rtt_s,
            "server_time_s": server_time_s,
            "overhead_s": max(0.0, client_rtt_s - server_time_s),
            "success": bool(data.get("success")),
        })
        if i % 10 == 0:
            print(f"  {i}/{len(gt_rows)} ...")

    outdir = Path(args.outdir) / args.floor
    outdir.mkdir(parents=True, exist_ok=True)

    if records:
        with (outdir / "per_query.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            w.writeheader()
            w.writerows(records)

        payloads = [r["payload_bytes"] for r in records]
        rtts = [r["client_rtt_s"] for r in records]
        servers = [r["server_time_s"] for r in records]
        overheads = [r["overhead_s"] for r in records]
        summary = {
            "floor": args.floor, "n": len(records),
            "success_rate": sum(r["success"] for r in records) / len(records),
            "median_payload_kb": statistics.median(payloads) / 1024,
            "mean_payload_kb": statistics.mean(payloads) / 1024,
            "median_client_rtt_ms": statistics.median(rtts) * 1000,
            "median_server_time_ms": statistics.median(servers) * 1000,
            "median_overhead_ms": statistics.median(overheads) * 1000,
            "p90_client_rtt_ms": sorted(rtts)[int(len(rtts) * 0.9)] * 1000,
        }
        print("\n" + "\n".join(f"  {k}: {v}" for k, v in summary.items()))
        import json
        (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    resp = requests.get(f"{base_url}/resource_stats", timeout=5)
    stats = resp.json()
    if stats:
        with (outdir / "resource_stats.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
            w.writeheader()
            w.writerows(stats)
        cpu = [s["cpu_pct"] for s in stats]
        mem = [s["mem_rss_mb"] for s in stats]
        print(f"\nresource samples: n={len(stats)}  "
              f"cpu% median={statistics.median(cpu):.1f} max={max(cpu):.1f}  "
              f"mem_rss_mb median={statistics.median(mem):.0f} max={max(mem):.0f}")
        if "gpu_util_pct" in stats[0]:
            gpu = [s["gpu_util_pct"] for s in stats]
            gmem = [s["gpu_mem_mb"] for s in stats]
            print(f"gpu_util% median={statistics.median(gpu):.1f} max={max(gpu):.1f}  "
                  f"gpu_mem_mb median={statistics.median(gmem):.0f} max={max(gmem):.0f}")

    print(f"\nwrote {outdir}")


if __name__ == "__main__":
    main()

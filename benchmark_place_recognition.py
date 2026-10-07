"""
Benchmark global place-recognition descriptors on the existing indoor maps.

The script expects descriptor files in each floor data directory, saved as either:
  - dict: {"0001": np.ndarray[D], "0002": ...}
  - array: np.ndarray[N, D] aligned with sorted keyframe folders

It runs a leave-one-out retrieval benchmark per floor:
  query = each keyframe descriptor
  database = all keyframes from the same floor, excluding the query itself
  positive = any keyframe within --positive-radius meters of the query camera pose

Outputs CSV and JSON summaries under benchmark_results/place_recognition/.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from core.topology import get_enabled_floors, load_building_config


BUILDING_CONFIG_PATH = Path("config/building.json")
DEFAULT_OUTPUT_DIR = Path("benchmark_results/place_recognition")


MODEL_FILES: dict[str, list[str]] = {
    "PNetVLAD": ["global_descriptors_pnetvlad.npy", "global_descriptors.npy"],
    "CosPlace512": ["global_descriptors_cosplace512.npy"],
    "CosPlace2048": ["global_descriptors_cosplace2048.npy", "global_descriptors_cosplace.npy"],
    "EigenPlaces512": ["global_descriptors_eigenplaces512.npy"],
    "EigenPlaces2048": ["global_descriptors_eigenplaces2048.npy"],
    "MixVPR512": ["global_descriptors_mixvpr512.npy"],
    "MixVPR4096": ["global_descriptors_mixvpr4096.npy"],
    "AnyLoc": ["global_descriptors_anyloc.npy"],
    "SALAD2048": ["global_descriptors_salad2048.npy"],
    "SALAD8192": ["global_descriptors_salad8192.npy"],
    "Megaloc": ["global_descriptors_megaloc.npy", "global_descriptors_megaloc8448.npy"],
}


@dataclass
class BenchmarkRow:
    model: str
    floor_id: str
    descriptor_file: str
    num_keyframes: int
    num_queries: int
    descriptor_dim: int
    descriptor_mb: float
    positive_radius_m: float
    min_id_gap: int
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    map: float
    median_first_positive_rank: float
    mean_retrieval_ms: float
    p95_retrieval_ms: float


def _load_floors(selected_floor_ids: Iterable[str] | None) -> list[dict]:
    if not BUILDING_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing {BUILDING_CONFIG_PATH}")
    config = load_building_config(str(BUILDING_CONFIG_PATH))
    floors = get_enabled_floors(config)
    if selected_floor_ids:
        selected = set(selected_floor_ids)
        floors = [floor for floor in floors if floor["id"] in selected]
    return floors


def _keyframe_dirs(data_dir: Path) -> list[Path]:
    keyframes_dir = data_dir / "keyframes"
    return sorted([path for path in keyframes_dir.iterdir() if path.is_dir()])


def _load_positions(kf_dirs: list[Path]) -> np.ndarray:
    positions = []
    for kf_dir in kf_dirs:
        position = _load_keyframe_position(kf_dir / "pose.txt")
        if position is None:
            positions.append([np.nan, np.nan, np.nan])
        else:
            positions.append(np.asarray(position, dtype=np.float32))
    return np.asarray(positions, dtype=np.float32)


def _load_keyframe_position(pose_path: Path) -> np.ndarray | None:
    if not pose_path.exists():
        return None
    lines = [
        line.strip()
        for line in pose_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if len(lines) < 4:
        return None
    try:
        tcw = np.array([[float(x) for x in line.split()] for line in lines[:4]], dtype=np.float32)
    except ValueError:
        return None
    r = tcw[:3, :3]
    t = tcw[:3, 3]
    return -r.T @ t


def _load_descriptor_file(path: Path, kf_dirs: list[Path]) -> np.ndarray:
    raw = np.load(path, allow_pickle=True)
    if isinstance(raw, np.ndarray) and raw.dtype == object and raw.shape == ():
        raw = raw.item()

    if isinstance(raw, dict):
        rows = []
        missing = []
        for kf_dir in kf_dirs:
            desc = raw.get(kf_dir.name)
            if desc is None:
                missing.append(kf_dir.name)
                rows.append(None)
            else:
                rows.append(np.asarray(desc, dtype=np.float32).reshape(-1))
        if missing:
            raise ValueError(f"{path.name} missing {len(missing)} keyframes, first={missing[:5]}")
        return np.vstack(rows).astype(np.float32)

    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{path.name} must be a dict or a 2D array, got shape={arr.shape}")
    if arr.shape[0] != len(kf_dirs):
        raise ValueError(
            f"{path.name} has {arr.shape[0]} descriptors but {len(kf_dirs)} keyframes"
        )
    return arr


def _l2_normalize(desc: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    norm = np.maximum(norm, 1e-12)
    return (desc / norm).astype(np.float32)


def _average_precision(ranked_positive: np.ndarray) -> float:
    positive_count = int(ranked_positive.sum())
    if positive_count == 0:
        return float("nan")
    hit_positions = np.flatnonzero(ranked_positive) + 1
    precisions = np.arange(1, positive_count + 1, dtype=np.float32) / hit_positions
    return float(np.mean(precisions))


def _evaluate_floor(
    model: str,
    floor_id: str,
    desc_path: Path,
    descriptors: np.ndarray,
    positions: np.ndarray,
    positive_radius_m: float,
    min_id_gap: int,
    recall_ks: tuple[int, ...],
) -> BenchmarkRow:
    descriptors = _l2_normalize(descriptors)
    n, dim = descriptors.shape
    valid_pose = np.isfinite(positions).all(axis=1)
    id_indices = np.arange(n)

    recalls = {k: [] for k in recall_ks}
    reciprocal_ranks = []
    aps = []
    first_positive_ranks = []
    retrieval_ms = []
    num_queries = 0

    for query_idx in range(n):
        if not valid_pose[query_idx]:
            continue

        dists = np.linalg.norm(positions - positions[query_idx], axis=1)
        positives = (
            (dists <= positive_radius_m)
            & valid_pose
            & (id_indices != query_idx)
            & (np.abs(id_indices - query_idx) >= min_id_gap)
        )
        if not positives.any():
            continue

        start = time.perf_counter()
        scores = descriptors @ descriptors[query_idx]
        scores[query_idx] = -np.inf
        # Exclude the temporal-neighbor window from the GALLERY too, not just from
        # the positive set. Otherwise near-duplicate adjacent keyframes occupy the
        # top ranks (they're excluded as positives but still retrieved), crushing
        # R@1/R@5 identically for every model — a methodology artifact.
        scores[np.abs(id_indices - query_idx) < min_id_gap] = -np.inf
        ranking = np.argsort(-scores)
        retrieval_ms.append((time.perf_counter() - start) * 1000.0)

        ranked_positive = positives[ranking]
        positive_positions = np.flatnonzero(ranked_positive)
        if len(positive_positions) == 0:
            first_rank = np.inf
            reciprocal_ranks.append(0.0)
        else:
            first_rank = int(positive_positions[0]) + 1
            reciprocal_ranks.append(1.0 / first_rank)
            first_positive_ranks.append(float(first_rank))

        for k in recall_ks:
            recalls[k].append(float(ranked_positive[:k].any()))
        aps.append(_average_precision(ranked_positive))
        num_queries += 1

    def mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else float("nan")

    return BenchmarkRow(
        model=model,
        floor_id=floor_id,
        descriptor_file=desc_path.name,
        num_keyframes=n,
        num_queries=num_queries,
        descriptor_dim=dim,
        descriptor_mb=float(descriptors.nbytes / (1024 * 1024)),
        positive_radius_m=float(positive_radius_m),
        min_id_gap=int(min_id_gap),
        recall_at_1=mean(recalls.get(1, [])),
        recall_at_5=mean(recalls.get(5, [])),
        recall_at_10=mean(recalls.get(10, [])),
        mrr=mean(reciprocal_ranks),
        map=mean(aps),
        median_first_positive_rank=float(np.median(first_positive_ranks))
        if first_positive_ranks
        else float("nan"),
        mean_retrieval_ms=mean(retrieval_ms),
        p95_retrieval_ms=float(np.percentile(retrieval_ms, 95)) if retrieval_ms else float("nan"),
    )


def _resolve_model_files(data_dir: Path, selected_models: Iterable[str] | None) -> list[tuple[str, Path]]:
    model_names = list(selected_models) if selected_models else list(MODEL_FILES)
    resolved = []
    for model_name in model_names:
        candidates = MODEL_FILES.get(model_name)
        if candidates is None:
            candidates = [f"global_descriptors_{model_name.lower()}.npy"]
        for filename in candidates:
            path = data_dir / filename
            if path.exists():
                resolved.append((model_name, path))
                break
    return resolved


def _write_outputs(rows: list[BenchmarkRow], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "summary.csv"
    json_path = output_dir / "summary.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))

    with json_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(row) for row in rows], f, indent=2)

    print(f"\nWrote {csv_path}")
    print(f"Wrote {json_path}")


def _print_summary(rows: list[BenchmarkRow]) -> None:
    rows = sorted(rows, key=lambda r: (np.nan_to_num(r.recall_at_1, nan=-1.0), -r.mean_retrieval_ms), reverse=True)
    print("\nmodel,floor,R@1,R@5,R@10,mAP,MRR,mean_ms,dim,queries,file")
    for row in rows:
        print(
            f"{row.model},{row.floor_id},"
            f"{row.recall_at_1:.4f},{row.recall_at_5:.4f},{row.recall_at_10:.4f},"
            f"{row.map:.4f},{row.mrr:.4f},{row.mean_retrieval_ms:.3f},"
            f"{row.descriptor_dim},{row.num_queries},{row.descriptor_file}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark VPR descriptor files on indoor keyframes.")
    parser.add_argument("--floor", action="append", dest="floors", help="Floor id to evaluate. Repeatable.")
    parser.add_argument("--model", action="append", dest="models", help="Model name to evaluate. Repeatable.")
    parser.add_argument("--positive-radius", type=float, default=1.0, help="Positive pose radius in meters.")
    parser.add_argument("--min-id-gap", type=int, default=5, help="Ignore near-duplicate temporal neighbors.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    floors = _load_floors(args.floors)
    rows: list[BenchmarkRow] = []

    for floor in floors:
        floor_id = floor["id"]
        data_dir = Path(floor["data_dir"])
        kf_dirs = _keyframe_dirs(data_dir)
        positions = _load_positions(kf_dirs)
        model_files = _resolve_model_files(data_dir, args.models)
        if not model_files:
            print(f"[{floor_id}] no descriptor files found")
            continue

        for model_name, desc_path in model_files:
            print(f"[{floor_id}] {model_name}: {desc_path.name}")
            try:
                descriptors = _load_descriptor_file(desc_path, kf_dirs)
                row = _evaluate_floor(
                    model=model_name,
                    floor_id=floor_id,
                    desc_path=desc_path,
                    descriptors=descriptors,
                    positions=positions,
                    positive_radius_m=args.positive_radius,
                    min_id_gap=args.min_id_gap,
                    recall_ks=(1, 5, 10),
                )
            except Exception as exc:
                print(f"  skipped: {exc}")
                continue
            rows.append(row)

    if not rows:
        print("No benchmark rows produced.")
        return

    _print_summary(rows)
    _write_outputs(rows, args.output_dir)


if __name__ == "__main__":
    main()

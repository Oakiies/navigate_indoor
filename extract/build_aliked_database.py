"""Build an ALIKED keyframe database from the existing ORB keyframes.

Mirror of build_superpoint_database.py but with an ALIKED front-end. Produces
map_data/<floor>/keyframes_aliked/ where each ALIKED keypoint inherits the 3D
map-point id of the nearest ORB keypoint (<= max_distance px) — a SINGLE borrow
straight from the ORB-SLAM geometry (no SLAM re-run, mappoints.npy untouched).

This removes the double-borrow handicap in poc_aliked_lightglue/run_poc.py's
metric B, letting ALIKED be compared to SuperPoint apples-to-apples.

Run from navigate_indoor/:
    py extract/build_aliked_database.py --floor floor2 --floor floor3 --floor floor5
    py extract/build_aliked_database.py            # all enabled floors
    py extract/build_aliked_database.py --force     # overwrite existing
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poc_aliked_lightglue.features import AlikedExtractor

BUILDING_CONFIG_PATH = Path('config/building.json')


def load_building_config(path):
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def get_enabled_floors(config, floor_ids=None):
    floors = [f for f in config.get('floors', []) if f.get('enabled', True)]
    if floor_ids:
        wanted = set(floor_ids)
        floors = [f for f in floors if f.get('id') in wanted]
    return floors


def nearest_transfer(feat_kpts, orb_kpts, orb_mp_ids, max_distance_px):
    """Assign each fresh keypoint the map-point id of the nearest valid ORB kpt."""
    assigned = np.full(len(feat_kpts), -1, dtype=np.int64)
    if len(feat_kpts) == 0 or len(orb_kpts) == 0 or len(orb_mp_ids) == 0:
        return assigned, 0
    valid = orb_mp_ids > 0
    if not np.any(valid):
        return assigned, 0
    source_kpts = orb_kpts[valid].astype(np.float32)
    source_ids = orb_mp_ids[valid].astype(np.int64)
    max_dist_sq = float(max_distance_px) ** 2
    chunk = 512
    for start in range(0, len(feat_kpts), chunk):
        block = feat_kpts[start:start + chunk].astype(np.float32)
        diff = block[:, None, :] - source_kpts[None, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        best = np.argmin(dist_sq, axis=1)
        best_dist_sq = dist_sq[np.arange(len(block)), best]
        keep = best_dist_sq <= max_dist_sq
        if np.any(keep):
            assigned[start:start + len(block)][keep] = source_ids[best[keep]]
    return assigned, int(np.count_nonzero(assigned > 0))


def copy_if_exists(src, dst):
    if src.exists():
        shutil.copy2(src, dst)
        return True
    return False


def process_floor(floor_config, extractor, max_distance_px=5.0, force=False):
    floor_id = floor_config['id']
    data_dir = Path(floor_config['data_dir'])
    src_root = data_dir / 'keyframes'
    dst_root = data_dir / 'keyframes_aliked'
    if not src_root.exists():
        raise FileNotFoundError(f'{src_root} does not exist')
    dst_root.mkdir(parents=True, exist_ok=True)
    report = {
        'floor_id': floor_id, 'data_dir': str(data_dir),
        'source_keyframes': str(src_root), 'output_keyframes': str(dst_root),
        'max_distance_px': float(max_distance_px), 'frames': [], 'started_at': time.time(),
    }
    keyframe_dirs = sorted([p for p in src_root.iterdir() if p.is_dir()])
    for index, src_dir in enumerate(keyframe_dirs, start=1):
        dst_dir = dst_root / src_dir.name
        dst_dir.mkdir(parents=True, exist_ok=True)
        if (dst_dir / 'descriptors.npy').exists() and not force:
            report['frames'].append({'keyframe_id': src_dir.name, 'status': 'skipped', 'reason': 'already_exists'})
            continue
        image_path = src_dir / 'image.png'
        if not image_path.exists():
            image_path = src_dir / 'image.jpg'
        if not image_path.exists():
            report['frames'].append({'keyframe_id': src_dir.name, 'status': 'failed', 'reason': 'image_missing'})
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            report['frames'].append({'keyframe_id': src_dir.name, 'status': 'failed', 'reason': 'image_decode_failed'})
            continue
        orb_kpts = np.load(src_dir / 'keypoints.npy').astype(np.float32)
        orb_mp_ids = np.load(src_dir / 'mappoint_ids.npy')
        kpts, desc, scores = extractor.extract(image)
        mp_ids, matched = nearest_transfer(kpts, orb_kpts, orb_mp_ids, max_distance_px)
        np.save(dst_dir / 'keypoints.npy', kpts.astype(np.float32))
        np.save(dst_dir / 'descriptors.npy', desc.astype(np.float32))
        np.save(dst_dir / 'keypoint_scores.npy', scores.astype(np.float32))
        np.save(dst_dir / 'mappoint_ids.npy', mp_ids.astype(np.int64))
        copy_if_exists(src_dir / 'pose.txt', dst_dir / 'pose.txt')
        if not copy_if_exists(src_dir / 'image.png', dst_dir / 'image.png'):
            copy_if_exists(src_dir / 'image.jpg', dst_dir / 'image.jpg')
        report['frames'].append({
            'keyframe_id': src_dir.name, 'status': 'ok',
            'num_aliked_keypoints': int(len(kpts)), 'num_assigned_mappoints': int(matched),
        })
        if index % 200 == 0 or index == len(keyframe_dirs):
            print(f'[{floor_id}] {index}/{len(keyframe_dirs)} keyframes processed')
    report['finished_at'] = time.time()
    report['duration_seconds'] = report['finished_at'] - report['started_at']
    ok = [f for f in report['frames'] if f['status'] == 'ok']
    report['num_frames'] = len(report['frames'])
    report['num_success'] = len(ok)
    report['num_skipped'] = sum(1 for f in report['frames'] if f['status'] == 'skipped')
    report['num_failed'] = sum(1 for f in report['frames'] if f['status'] == 'failed')
    if ok:
        assigned = [f['num_assigned_mappoints'] for f in ok]
        report['assigned_mappoints_median'] = float(np.median(assigned))
        report['assigned_mappoints_mean'] = float(np.mean(assigned))
    report_path = data_dir / 'aliked_build_report.json'
    with open(report_path, 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    med = report.get('assigned_mappoints_median', 0)
    print(f"[{floor_id}] done: {report['num_success']} ok, {report['num_skipped']} skipped, "
          f"3D/keyframe median={med:.0f} -> {report_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description='Build ALIKED keyframe databases from ORB keyframes.')
    parser.add_argument('--floor', action='append', dest='floors', help='Only this floor id (repeatable).')
    parser.add_argument('--max-distance', type=float, default=5.0, help='Max px distance to inherit an ORB map point.')
    parser.add_argument('--force', action='store_true', help='Overwrite existing ALIKED keyframes.')
    parser.add_argument('--max-keypoints', type=int, default=2048)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    config = load_building_config(BUILDING_CONFIG_PATH)
    floors = get_enabled_floors(config, args.floors)
    if not floors:
        raise SystemExit('No enabled floors matched the request.')
    extractor = AlikedExtractor(max_keypoints=args.max_keypoints, device=args.device)
    reports = [process_floor(f, extractor, max_distance_px=args.max_distance, force=args.force) for f in floors]
    print(json.dumps({
        'floors': [r['floor_id'] for r in reports],
        'total_success': sum(r['num_success'] for r in reports),
        'total_skipped': sum(r['num_skipped'] for r in reports),
        'total_failed': sum(r['num_failed'] for r in reports),
    }, indent=2))


if __name__ == '__main__':
    main()

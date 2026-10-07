"""
Extract MegaLoc global descriptors for all enabled floors.

Usage:
    # All floors
    py extract/extract_megaloc_features.py

    # Specific floor(s)
    py extract/extract_megaloc_features.py --floor floor5

    # Re-extract even if file already exists
    py extract/extract_megaloc_features.py --overwrite

Output:
    map_data/<floor_data_dir>/global_descriptors_megaloc.npy
    (dict: {keyframe_id_str: np.ndarray shape (8448,)})

Weights are downloaded automatically from HuggingFace on first run
and cached in ~/.cache/huggingface/
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

# Add parent dir to path so we can import from core/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.topology import load_building_config, get_enabled_floors
from core.localization import extract_global_features, load_megaloc_model

BUILDING_CONFIG_PATH = Path('config/building.json')


def _load_target_floors(selected_floor_ids=None):
    if BUILDING_CONFIG_PATH.exists():
        building_config = load_building_config(str(BUILDING_CONFIG_PATH))
        floors = get_enabled_floors(building_config)
    else:
        floors = [{'id': 'floor5', 'label': 'Floor 5', 'data_dir': 'map_data/result_floor5_6'}]

    if selected_floor_ids:
        selected = set(selected_floor_ids)
        floors = [f for f in floors if f['id'] in selected]

    return floors


def _extract_floor(floor: dict, model, device: str, overwrite: bool = False) -> bool:
    floor_id = floor['id']
    data_dir = Path(floor['data_dir'])
    keyframes_dir = data_dir / 'keyframes'
    out_path = data_dir / 'global_descriptors_megaloc.npy'

    if not keyframes_dir.exists():
        print(f"  Skipping {floor_id}: {keyframes_dir} not found")
        return False

    if out_path.exists() and not overwrite:
        print(f"  Skipping {floor_id}: {out_path.name} already exists (use --overwrite to redo)")
        return True

    kf_dirs = sorted([d for d in keyframes_dir.iterdir() if d.is_dir()])
    print(f"\n[{floor_id}] Extracting MegaLoc descriptors ({len(kf_dirs)} keyframes)...")

    descriptors: dict[str, np.ndarray] = {}
    failed = 0
    for kf_dir in tqdm(kf_dirs, desc=floor_id):
        img_path = kf_dir / 'image.jpg'
        if not img_path.exists():
            img_path = kf_dir / 'image.png'
        if not img_path.exists():
            print(f"  Warning: no image in {kf_dir}")
            failed += 1
            continue

        try:
            desc = extract_global_features(img_path, model)
            descriptors[kf_dir.name] = desc
        except Exception as exc:
            print(f"  Error on {img_path.name}: {exc}")
            failed += 1

    np.save(out_path, descriptors)
    print(f"  Saved {len(descriptors)} descriptors -> {out_path}")
    if failed:
        print(f"  ({failed} keyframes skipped due to errors)")
    return True


def _load_onnx_megaloc(onnx_path: Path):
    """Local ONNX MegaLoc instead of the HuggingFace download.

    OnnxMegaLoc is a drop-in for extract_global_features (nn.Module subclass,
    same _retrieval_backend/_input_size tags), and it is the model the
    accelerated runtime queries with — so a database built this way is produced
    by the exact pipeline that will later search it.
    """
    from poc_megaloc_onnx.onnx_megaloc import OnnxMegaLoc
    if not onnx_path.exists():
        raise SystemExit(f"--onnx given but {onnx_path} not found")
    print(f"Loading ONNX MegaLoc from {onnx_path}...")
    return OnnxMegaLoc(str(onnx_path))


def extract_features(selected_floor_ids=None, overwrite: bool = False, onnx: str | None = None):
    floors = _load_target_floors(selected_floor_ids)
    if not floors:
        print("No enabled floors found.")
        return

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if onnx:
        model = _load_onnx_megaloc(Path(onnx))
    else:
        print("Loading MegaLoc model (downloading weights if needed)...")
        model = load_megaloc_model()
    model = model.to(device)
    model.eval()
    print(f"Model ready on {device}. Output dim: 8448\n")

    ok = sum(_extract_floor(f, model, device, overwrite) for f in floors)
    print(f"\nDone. {ok}/{len(floors)} floor(s) processed.")
    print("\nNext steps:")
    print("  1. Set RETRIEVAL_MODE = 'megaloc' in localization_config.py")
    print("  2. Restart the server: py app_new.py")


def _parse_args():
    parser = argparse.ArgumentParser(description='Extract MegaLoc descriptors for all enabled floors.')
    parser.add_argument('--floor', action='append', dest='floors',
                        help='Process only the given floor id (repeat for multiple).')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing global_descriptors_megaloc.npy files.')
    parser.add_argument('--onnx', nargs='?', const='poc_megaloc_onnx/megaloc_fp16.onnx',
                        default=None,
                        help='Use a local ONNX MegaLoc instead of the HuggingFace weights '
                             '(default path: poc_megaloc_onnx/megaloc_fp16.onnx).')
    return parser.parse_args()


if __name__ == '__main__':
    args = _parse_args()
    extract_features(selected_floor_ids=args.floors, overwrite=args.overwrite, onnx=args.onnx)

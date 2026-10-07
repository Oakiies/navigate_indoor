"""
Extract VPR descriptors for benchmark_place_recognition.py.

Supported models:
  - netvlad: uses the project's existing NetVLAD loader.
  - salad8192: loads official SALAD via torch.hub by default.
  - salad2048: builds SALAD-2048; pass --ckpt with the official checkpoint.
  - mixvpr4096 / mixvpr512: builds official MixVPR from a local clone; pass
    --repo and --ckpt.

Examples:
  py extract/extract_vpr_features.py --model netvlad --floor floor5
  py extract/extract_vpr_features.py --model salad8192 --floor floor5
  py extract/extract_vpr_features.py --model salad2048 --repo C:\\src\\salad --ckpt weights\\dino_salad_2048_64.ckpt
  py extract/extract_vpr_features.py --model mixvpr4096 --repo C:\\src\\MixVPR --ckpt weights\\resnet50_MixVPR_4096.ckpt
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.topology import get_enabled_floors, load_building_config


BUILDING_CONFIG_PATH = Path("config/building.json")
LEGACY_CENTROID_CANDIDATES = [Path("result_IMG_5003_2/netvlad_centroids.npy")]

MODEL_OUTPUT_FILES = {
    "netvlad": "global_descriptors_pnetvlad.npy",
    "salad2048": "global_descriptors_salad2048.npy",
    "salad8192": "global_descriptors_salad8192.npy",
    "mixvpr512": "global_descriptors_mixvpr512.npy",
    "mixvpr4096": "global_descriptors_mixvpr4096.npy",
}

MODEL_INPUT_SIZES = {
    "netvlad": (480, 640),
    "salad2048": (322, 322),
    "salad8192": (322, 322),
    "mixvpr512": (320, 320),
    "mixvpr4096": (320, 320),
}


def _load_target_floors(selected_floor_ids: list[str] | None) -> list[dict]:
    if BUILDING_CONFIG_PATH.exists():
        config = load_building_config(str(BUILDING_CONFIG_PATH))
        floors = get_enabled_floors(config)
    else:
        floors = [{"id": "floor5", "label": "Floor 5", "data_dir": "map_data/result_floor5_6"}]

    if selected_floor_ids:
        selected = set(selected_floor_ids)
        floors = [floor for floor in floors if floor["id"] in selected]
    return floors


def _resolve_shared_centroids_path(floors: list[dict]) -> Path | None:
    for floor in floors:
        candidate = Path(floor["data_dir"]) / "netvlad_centroids.npy"
        if candidate.exists():
            return candidate
    for candidate in LEGACY_CENTROID_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def _ensure_floor_centroids(data_dir: Path, shared_centroids_path: Path | None) -> Path | None:
    destination = data_dir / "netvlad_centroids.npy"
    if destination.exists() or shared_centroids_path is None:
        return destination if destination.exists() else None
    shutil.copy(shared_centroids_path, destination)
    print(f"Copied NetVLAD centroids to {destination}")
    return destination


def _strip_state_dict_prefixes(state_dict: dict) -> dict:
    cleaned = {}
    for key, value in state_dict.items():
        for prefix in ("model.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = value
    return cleaned


def _load_checkpoint(model: torch.nn.Module, ckpt_path: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(_strip_state_dict_prefixes(state_dict), strict=True)


def _load_netvlad(floors: list[dict]) -> torch.nn.Module:
    from core.localization import load_netvlad_model

    shared_centroids = _resolve_shared_centroids_path(floors)
    if shared_centroids is None:
        raise FileNotFoundError("No netvlad_centroids.npy found in enabled floors.")
    for floor in floors:
        _ensure_floor_centroids(Path(floor["data_dir"]), shared_centroids)
    return load_netvlad_model(shared_centroids)


def _load_salad(model_name: str, repo_path: Path | None, ckpt_path: Path | None) -> torch.nn.Module:
    if model_name == "salad8192":
        agg_args = None
        pretrained = ckpt_path is None
    else:
        # 64 clusters * 32 dims = 2048 plus 64-token descriptor.
        agg_args = {"num_channels": 768, "num_clusters": 64, "cluster_dim": 32, "token_dim": 64}
        pretrained = False
        if ckpt_path is None:
            raise ValueError("salad2048 requires --ckpt for dino_salad_2048_64 weights.")

    hub_repo = str(repo_path.resolve()) if repo_path is not None else "serizba/salad"
    hub_kwargs = {"source": "local"} if repo_path is not None else {}
    model = torch.hub.load(
        hub_repo,
        "dinov2_salad",
        pretrained=pretrained,
        agg_args=agg_args,
        **hub_kwargs,
    )
    if ckpt_path is not None:
        _load_checkpoint(model, ckpt_path)
    return model


def _load_mixvpr(model_name: str, repo_path: Path | None, ckpt_path: Path | None) -> torch.nn.Module:
    if repo_path is None:
        raise ValueError("MixVPR requires --repo pointing to a local clone of https://github.com/amaralibey/MixVPR")
    if ckpt_path is None:
        raise ValueError("MixVPR requires --ckpt with the official pretrained checkpoint.")
    sys.path.insert(0, str(repo_path.resolve()))

    from models import helper

    class MixVPRModel(nn.Module):
        def __init__(self, backbone_arch: str, layers_to_crop: list[int], agg_config: dict):
            super().__init__()
            self.backbone = helper.get_backbone(
                backbone_arch=backbone_arch,
                pretrained=True,
                layers_to_freeze=1,
                layers_to_crop=layers_to_crop,
            )
            self.aggregator = helper.get_aggregator("MixVPR", agg_config)

        def forward(self, x):
            return self.aggregator(self.backbone(x))

    if model_name == "mixvpr512":
        out_channels = 256
        out_rows = 2
    else:
        out_channels = 1024
        out_rows = 4
    model = MixVPRModel(
        backbone_arch="resnet50",
        layers_to_crop=[4],
        agg_config={
            "in_channels": 1024,
            "in_h": 20,
            "in_w": 20,
            "out_channels": out_channels,
            "mix_depth": 4,
            "mlp_ratio": 1,
            "out_rows": out_rows,
        },
    )
    _load_checkpoint(model, ckpt_path)
    return model


def _load_model(
    model_name: str,
    floors: list[dict],
    repo_path: Path | None,
    ckpt_path: Path | None,
    device: str,
) -> torch.nn.Module:
    if model_name == "netvlad":
        model = _load_netvlad(floors)
    elif model_name.startswith("salad"):
        model = _load_salad(model_name, repo_path, ckpt_path)
    elif model_name.startswith("mixvpr"):
        model = _load_mixvpr(model_name, repo_path, ckpt_path)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    model = model.to(device)
    model.eval()
    return model


def _image_transform(model_name: str) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(MODEL_INPUT_SIZES[model_name]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def _image_path(kf_dir: Path) -> Path | None:
    for name in ("image.jpg", "image.png", "image.jpeg"):
        path = kf_dir / name
        if path.exists():
            return path
    return None


def _forward_descriptor(model: torch.nn.Module, batch: torch.Tensor) -> np.ndarray:
    with torch.inference_mode():
        desc = model(batch)
        if isinstance(desc, dict):
            desc = desc.get("global_descriptor", next(iter(desc.values())))
        if isinstance(desc, (tuple, list)):
            desc = desc[0]
        if not torch.is_tensor(desc):
            desc = torch.as_tensor(desc)
        if desc.ndim > 2:
            desc = torch.flatten(desc, 1)
        desc = torch.nn.functional.normalize(desc.float(), p=2, dim=1)
    return desc.detach().cpu().numpy().astype(np.float32)


def _extract_floor(
    floor: dict,
    model_name: str,
    model: torch.nn.Module,
    device: str,
    batch_size: int,
    overwrite: bool,
) -> bool:
    floor_id = floor["id"]
    data_dir = Path(floor["data_dir"])
    keyframes_dir = data_dir / "keyframes"
    out_path = data_dir / MODEL_OUTPUT_FILES[model_name]

    if not keyframes_dir.exists():
        print(f"Skipping {floor_id}: {keyframes_dir} not found")
        return False
    if out_path.exists() and not overwrite:
        print(f"Skipping {floor_id}: {out_path.name} exists (use --overwrite)")
        return True

    kf_dirs = sorted([path for path in keyframes_dir.iterdir() if path.is_dir()])
    transform = _image_transform(model_name)
    descriptors: dict[str, np.ndarray] = {}
    batch_tensors = []
    batch_ids = []
    failed = 0

    print(f"\n[{floor_id}] Extracting {model_name} descriptors ({len(kf_dirs)} keyframes)")
    for kf_dir in tqdm(kf_dirs, desc=f"{floor_id}:{model_name}"):
        img_path = _image_path(kf_dir)
        if img_path is None:
            failed += 1
            continue
        try:
            image = Image.open(img_path).convert("RGB")
            batch_tensors.append(transform(image))
            batch_ids.append(kf_dir.name)
        except Exception as exc:
            print(f"  failed {kf_dir.name}: {exc}")
            failed += 1
            continue

        if len(batch_tensors) >= batch_size:
            batch = torch.stack(batch_tensors, dim=0).to(device, non_blocking=True)
            descs = _forward_descriptor(model, batch)
            descriptors.update({key: desc for key, desc in zip(batch_ids, descs)})
            batch_tensors.clear()
            batch_ids.clear()

    if batch_tensors:
        batch = torch.stack(batch_tensors, dim=0).to(device, non_blocking=True)
        descs = _forward_descriptor(model, batch)
        descriptors.update({key: desc for key, desc in zip(batch_ids, descs)})

    np.save(out_path, descriptors)
    print(f"  Saved {len(descriptors)} descriptors -> {out_path}")
    if failed:
        print(f"  ({failed} keyframes skipped)")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract NetVLAD, SALAD, or MixVPR descriptors.")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_OUTPUT_FILES))
    parser.add_argument("--floor", action="append", dest="floors", help="Floor id; repeat for multiple floors.")
    parser.add_argument("--repo", type=Path, help="Local SALAD/MixVPR repo path when needed.")
    parser.add_argument("--ckpt", type=Path, help="Checkpoint path for SALAD2048 or MixVPR variants.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    floors = _load_target_floors(args.floors)
    if not floors:
        print("No floors selected.")
        return

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    print(f"Loading {args.model} on {device}...")
    model = _load_model(args.model, floors, args.repo, args.ckpt, device)
    completed = 0
    for floor in floors:
        if _extract_floor(floor, args.model, model, device, args.batch_size, args.overwrite):
            completed += 1
    print(f"\nDone. {completed}/{len(floors)} floor(s) processed.")


if __name__ == "__main__":
    main()

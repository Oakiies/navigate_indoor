"""
Localizer class — per-floor localization state.
Uses the retrieval backend registry and localization_config for all tunable params.
"""
import cv2
import numpy as np
import torch
import json
import threading
from pathlib import Path

import core.localization as loc
import core.retrieval as retrieval
import core.navigation as nav
from core.topology import load_graph
import localization_config as lc


# Shared retrieval models, keyed by backend.model_cache_key(). Multiple floors
# that use the same (floor-independent) model — e.g. MegaLoc/CosPlace — share a
# single GPU-resident instance instead of each loading its own copy. This is
# what makes parallel preloading of every floor safe (no N× GPU model loads).
_RETRIEVAL_MODEL_CACHE: dict[str, torch.nn.Module] = {}
_RETRIEVAL_MODEL_CACHE_LOCK = threading.Lock()


def _get_cached_retrieval_model(backend, data_dir: Path, cfg: dict, device: str):
    key = backend.model_cache_key(data_dir, cfg)
    model = _RETRIEVAL_MODEL_CACHE.get(key)
    if model is not None:
        return model
    with _RETRIEVAL_MODEL_CACHE_LOCK:
        model = _RETRIEVAL_MODEL_CACHE.get(key)
        if model is None:
            model = backend.load_model(data_dir, cfg).to(device)
            _RETRIEVAL_MODEL_CACHE[key] = model
        return model


def clear_retrieval_model_cache() -> None:
    """Drop all cached retrieval models (e.g. after switching retrieval mode)."""
    with _RETRIEVAL_MODEL_CACHE_LOCK:
        _RETRIEVAL_MODEL_CACHE.clear()


def _find_h_matrix_path(data_dir: Path):
    candidates = sorted(data_dir.glob('H_matrix*_offset.npy'))
    return candidates[0] if candidates else None


DEFAULT_FLOOR_ID = 'floor5'
DEFAULT_DATA_DIR = Path('map_data/result_floor5_6')
DEFAULT_FLOOR_PLAN_PATH = Path('map/floor5.jpg')
DEFAULT_JSON_MAP_PATH = Path('json_map/floor5.json')


class Localizer:
    def __init__(
        self,
        floor_id: str = DEFAULT_FLOOR_ID,
        data_dir=None,
        floor_plan_path=None,
        json_map_path=None,
        matching_mode: str = 'orb',
        retrieval_mode: str | None = None,
    ):
        self.floor_id = floor_id
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.requested_matching_mode = matching_mode
        self.matching_mode = matching_mode

        # Resolve retrieval mode: arg → localization_config default
        mode = (retrieval_mode or lc.RETRIEVAL_MODE or 'netvlad').strip().lower()
        if mode not in retrieval.supported_modes():
            print(f"Warning: unknown retrieval mode {mode!r}, falling back to 'netvlad'")
            mode = 'netvlad'
        self.retrieval_mode = mode
        self._backend = retrieval.get_backend(self.retrieval_mode)
        self._backend_cfg = lc.BACKEND_CONFIGS.get(self.retrieval_mode, {})

        preferred_keyframes_dir = self.data_dir / (
            'keyframes_superpoint' if matching_mode == 'superpoint' else 'keyframes'
        )
        if matching_mode == 'superpoint' and not preferred_keyframes_dir.exists():
            print(f"Warning: {preferred_keyframes_dir} not found. Falling back to ORB keyframes.")
            self.matching_mode = 'orb'
            preferred_keyframes_dir = self.data_dir / 'keyframes'

        self.keyframes_dir = preferred_keyframes_dir

        # PCA path comes from backend config.
        # An empty pca_file means the backend needs no PCA (e.g. MegaLoc is
        # already L2-normalized) — do NOT fall back to the NetVLAD pca_model.pkl.
        pca_filename = self._backend.pca_file(self._backend_cfg)
        self.pca_model_path = self.data_dir / pca_filename if pca_filename else None

        self.floor_plan_path = Path(floor_plan_path) if floor_plan_path is not None else DEFAULT_FLOOR_PLAN_PATH
        self.json_map_path   = Path(json_map_path)   if json_map_path   is not None else DEFAULT_JSON_MAP_PATH
        self.debug_mode = False

        print(f"Initializing Localizer for {self.floor_id} "
              f"(match={self.matching_mode}, retrieval={self.retrieval_mode})...")

        self.K = loc.load_camera_intrinsics(self.data_dir)
        self.mappoint_dict = loc.load_mappoints(self.data_dir)

        desc_filename = self._backend.descriptor_file(self._backend_cfg)
        global_desc_path = self.data_dir / desc_filename
        self.database = loc.load_keyframe_database(self.keyframes_dir, global_desc_path=global_desc_path)
        self.pca_model = loc.load_pca_model(self.pca_model_path) if self.pca_model_path else None

        if self.pca_model:
            print("Applying PCA to database descriptors...")
            self.database['global_descriptors'] = loc.apply_pca(
                self.database['global_descriptors'], self.pca_model
            )

        self.floor_config = None
        self.H_matrix = None
        config_path = self.data_dir / 'floor_algin_offset_config.json'
        h_matrix_path = _find_h_matrix_path(self.data_dir)
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8-sig') as f:
                self.floor_config = json.load(f)
        if h_matrix_path and h_matrix_path.exists():
            self.H_matrix = np.load(h_matrix_path)

        # Load retrieval model via registry
        self.retrieval_model = None
        self.netvlad_model = None
        self._load_retrieval_model()

        # Verify descriptor dimension matches database
        self._verify_retrieval_dim()

        # Load navigation graph
        print("Loading Topology Graph...")
        self.G, self.nodes = load_graph(self.json_map_path, verbose=False)

        # Check ORB vs SuperPoint compatibility
        use_hloc = self.matching_mode == 'superpoint'
        for desc in self.database['descriptors']:
            if desc is not None and len(desc) > 0:
                if desc.shape[1] == 32:
                    print("WARNING: Map uses ORB descriptors — disabling SuperPoint/SuperGlue.")
                    self.matching_mode = 'orb'
                    use_hloc = False
                break

        self.superpoint_extractor = None
        self.superglue_matcher = None
        if use_hloc:
            print("Loading hloc models (SuperPoint + SuperGlue)...")
            try:
                from core.models import hloc_wrapper
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                self.superpoint_extractor = hloc_wrapper.HlocExtractor(
                    max_keypoints=2048, keypoint_threshold=0.005, device=device
                )
                self.superglue_matcher = hloc_wrapper.HlocMatcher(match_threshold=0.2, device=device)
                print(f"hloc models loaded on {device}")
            except Exception as e:
                print(f"Failed to load hloc models: {e}. Falling back to ORB.")
                self.matching_mode = 'orb'

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _load_retrieval_model(self) -> None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        try:
            self.retrieval_model = _get_cached_retrieval_model(
                self._backend, self.data_dir, self._backend_cfg, device
            )
        except Exception as exc:
            print(f"Warning: {self.retrieval_mode} load failed: {exc}")
            if self.retrieval_mode != 'netvlad':
                print("Falling back to NetVLAD retrieval model.")
                self.retrieval_mode = 'netvlad'
                self._backend = retrieval.get_backend('netvlad')
                self._backend_cfg = lc.BACKEND_CONFIGS.get('netvlad', {})
                # Reload PCA for NetVLAD
                pca_filename = self._backend.pca_file(self._backend_cfg)
                self.pca_model_path = self.data_dir / (pca_filename or 'pca_model.pkl')
                try:
                    self.retrieval_model = _get_cached_retrieval_model(
                        self._backend, self.data_dir, self._backend_cfg, device
                    )
                    self.pca_model = loc.load_pca_model(self.pca_model_path)
                    if self.pca_model is not None:
                        print("Applying NetVLAD PCA after fallback...")
                        self.database['global_descriptors'] = loc.apply_pca(
                            self.database['global_descriptors'], self.pca_model
                        )
                except Exception as exc2:
                    print(f"NetVLAD fallback also failed: {exc2}")
        self.netvlad_model = self.retrieval_model

    def _verify_retrieval_dim(self) -> None:
        db_descs = self.database.get('global_descriptors')
        if (
            self.retrieval_model is None
            or not isinstance(db_descs, np.ndarray)
            or db_descs.ndim != 2
            or db_descs.shape[0] == 0
        ):
            return
        db_dim = int(db_descs.shape[1])
        probe_image = None
        if self.keyframes_dir.exists():
            for kf_dir in sorted(self.keyframes_dir.iterdir()):
                if not kf_dir.is_dir():
                    continue
                for ext in ('image.jpg', 'image.png'):
                    candidate = kf_dir / ext
                    if candidate.exists():
                        probe_image = candidate
                        break
                if probe_image:
                    break
        if probe_image is None:
            return
        try:
            probe = loc.extract_global_features(probe_image, self.retrieval_model)
            if self.pca_model is not None:
                probe = loc.apply_pca(
                    np.asarray(probe, dtype=np.float32).reshape(1, -1), self.pca_model
                ).reshape(-1)
            if int(np.asarray(probe).shape[0]) != db_dim:
                print(f"WARNING: Retrieval dim mismatch for {self.floor_id} — disabling retrieval model.")
                self.retrieval_model = None
                self.netvlad_model = None
        except Exception as probe_exc:
            print(f"Warning: retrieval dimension probe failed: {probe_exc}")

    # ── Public API ───────────────────────────────────────────────────────────

    def localize(self, image_input):
        """
        Localize a single frame (Path or numpy array).
        Returns (result dict, xy_map tuple or None).
        """
        img_name = (
            Path(image_input).name if isinstance(image_input, (str, Path)) else "frame_buffer"
        )
        print(f"\n--- Localizing: {img_name} ---")

        floor_plan_size = None
        if self.floor_plan_path.exists():
            img = cv2.imread(str(self.floor_plan_path))
            if img is not None:
                floor_plan_size = img.shape[:2]

        use_superpoint = self.matching_mode == 'superpoint'
        use_superglue = use_superpoint and self.superglue_matcher is not None

        p = lc.LOCALIZATION_PARAMS
        result = loc.localize_image(
            image_input,
            self.database,
            self.mappoint_dict,
            self.K,
            pca_model=self.pca_model,
            floor_config=self.floor_config,
            netvlad_model=self.retrieval_model,
            superpoint_extractor=self.superpoint_extractor,
            superglue_matcher=self.superglue_matcher,
            H_matrix=self.H_matrix,
            top_k=p['top_k'],
            reproj_threshold=p['reproj_threshold'],
            min_inliers=p['min_inliers'],
            min_inlier_ratio=p['min_inlier_ratio'],
            max_median_reproj_error=p['max_median_reproj_error'],
            floor_plan_size=floor_plan_size,
            verbose=False,
            debug_mode=self.debug_mode,
            allow_orb_fallback=False,
            allow_keyframe_fallback=False,
            use_superpoint=use_superpoint,
            use_superglue=use_superglue,
        )

        xy_map = None
        if result['success']:
            pos_3d = result['pose']['position']
            xy_map = loc.project_to_floor_plan(pos_3d, self.H_matrix, self.floor_config)
            print(
                f"Success! Map: ({xy_map[0]:.1f}, {xy_map[1]:.1f})"
                if xy_map is not None else "Success!"
            )
        else:
            print("Localization Failed.")

        if isinstance(result, dict):
            result['matching_mode'] = self.matching_mode
            result['requested_matching_mode'] = self.requested_matching_mode
            result['keyframes_dir'] = str(self.keyframes_dir)
            result['floor_id'] = self.floor_id
            result['retrieval_mode'] = self.retrieval_mode

        return result, xy_map

    def navigate(self, start_xy, target_room_name):
        """Calculate path from start_xy (pixels) to target_room_name."""
        if start_xy is None:
            return None, None
        pixel_x, pixel_y = start_xy
        start_node, _ = nav.find_nearest_node(self.G, self.nodes, pixel_x, pixel_y)
        end_node = nav.get_node_by_name(self.nodes, target_room_name)
        if not end_node:
            print(f"Error: Target '{target_room_name}' not found.")
            return None, None
        path_nodes = nav.find_path(self.G, start_node, end_node)
        if not path_nodes:
            print("Error: No path found.")
            return None, None
        return path_nodes, end_node

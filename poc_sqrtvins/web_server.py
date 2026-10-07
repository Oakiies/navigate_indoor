"""Mobile camera + DeviceMotion capture server for the sqrtVINS POC.

The browser owns the sensor clock and sends timestamped batches.  The server
propagates the 15-state square-root filter and uses DeviceOrientation as a
temporary attitude measurement.  Camera frames are saved for the next visual
front-end step; this endpoint intentionally does not pretend that monocular
images provide metric position by themselves.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import requests
from flask import Flask, jsonify, request, send_file, send_from_directory

from poc_sqrtvins.sqrt_filter import SquareRootEKF
from poc_sqrtvins.vins_model import ATT, POS, STATE_SIZE, propagate_filter


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
ENGINE = BASE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ENGINE))
RECORD_ROOT = BASE / "mobile_recordings"
RECORD_ROOT.mkdir(exist_ok=True)
PORT = int(os.environ.get("MOBILE_PORT", "8765"))
TOKEN = os.environ.get("MOBILE_TOKEN", "").strip()
WEBNAV_API_BASE = os.environ.get("WEBNAV_API_BASE", "http://127.0.0.1:5000").rstrip("/")
# The walk POC now runs the navigate_indoor services in-process.  The old
# WebNav HTTP proxy remains available only when explicitly enabled.
USE_WEBNAV_API = os.environ.get("MOBILE_USE_WEBNAV_API", "0").strip().lower() not in {"0", "false", "no", "off"}
MOBILE_MATCHING_MODE = os.environ.get("MOBILE_MATCHING_MODE", "superpoint").strip().lower()
MOBILE_RETRIEVAL_MODE = os.environ.get("MOBILE_RETRIEVAL_MODE", "megaloc").strip().lower()
MOBILE_ACCEL = os.environ.get("MOBILE_ACCEL", "1").strip().lower() not in {"0", "false", "no", "off"}

# Use the same floor map/database catalog as WebNav_front_back for the walk test.
# Select the small legacy dataset with MOBILE_PROFILE=poc_hor if needed.
MOBILE_PROFILE = os.environ.get("MOBILE_PROFILE", "webnav_floor5").strip().lower()
if MOBILE_PROFILE == "poc_hor":
    # poc_hor stores the legacy ORB keypoints under keyframes/ and has no
    # navigation graph; keep its runtime defaults isolated from WebNav.
    MOBILE_MATCHING_MODE = "orb"
WEBNAV_BACKEND_ROOT = Path(
    os.environ.get("WEBNAV_BACKEND_ROOT", ROOT / "WebNav_front_back" / "backend")
).resolve()
if MOBILE_PROFILE in {"webnav", "webnav_floor5", "floor5"}:
    MOBILE_FLOOR_ID = os.environ.get("MOBILE_FLOOR_ID", "floor5").strip() or "floor5"
    # Keep the map and localization assets owned by navigate_indoor.
    data_dirs = {
        "floor1": "result_floor1_4",
        "floor2": "result_floor2_6",
        "floor3": "result_floor3_6",
        "floor4": "result_floor4_5",
        "floor5": "result_floor5_6",
    }
    MOBILE_DATA_DIR = ENGINE / "map_data" / data_dirs.get(MOBILE_FLOOR_ID, "result_floor5_6")
    MOBILE_MAP_PATH = ENGINE / "map" / f"{MOBILE_FLOOR_ID}.jpg"
    MOBILE_JSON_MAP_PATH = ENGINE / "json_map" / f"{MOBILE_FLOOR_ID}.json"
else:
    MOBILE_FLOOR_ID = "hor"
    MOBILE_DATA_DIR = ROOT / "poc_hor" / "result_hor"
    MOBILE_MAP_PATH = ROOT / "poc_hor" / "map_hor.png"
    MOBILE_JSON_MAP_PATH = ROOT / "poc_tracking_continue" / "empty_graph.json"

app = Flask(__name__, static_folder=str(BASE), static_url_path="")


@app.errorhandler(500)
def _api_internal_error(error):
    """Keep API failures JSON so mobile clients can report the real cause."""
    if request.path.startswith("/api/"):
        original = getattr(error, "original_exception", None)
        detail = str(original or error)
        print(f"[api] {request.method} {request.path} failed: {detail}", flush=True)
        return jsonify(ok=False, error=f"internal server error: {detail}"), 500
    return error


sessions = {}
sessions_lock = threading.Lock()
_live_localizer = None
_live_localizers = {}
_live_covis = None
_live_localizer_lock = threading.Lock()
_poc_ar_v2 = None
_poc_ar_v2_lock = threading.Lock()
_destination_options = {}
_floor_catalog = None
_live_covis_floor_id = None


def _resolve_repo_path(value):
    path = Path(value)
    return path if path.is_absolute() else (ENGINE / path).resolve()


def _get_floor_catalog():
    """Discover floors that have a map, topology, and SuperPoint keyframes."""
    global _floor_catalog
    if _floor_catalog is not None:
        return _floor_catalog

    catalog = []
    building_path = ENGINE / "config" / "building.json"
    if MOBILE_PROFILE in {"webnav", "webnav_floor5", "floor5"} and building_path.exists():
        try:
            building = json.loads(building_path.read_text(encoding="utf-8"))
        except Exception:
            building = {}
        for item in building.get("floors", []):
            if not item.get("enabled", True):
                continue
            floor_id = str(item.get("id", "")).strip()
            if not floor_id:
                continue
            data_dir = _resolve_repo_path(item.get("data_dir", ""))
            map_path = _resolve_repo_path(item.get("map_image", ""))
            json_map_path = _resolve_repo_path(item.get("graph_json", ""))
            keyframes_dir = data_dir / "keyframes_superpoint"
            ready = bool(
                data_dir.exists()
                and map_path.exists()
                and json_map_path.exists()
                and keyframes_dir.exists()
            )
            catalog.append({
                "id": floor_id,
                "label": str(item.get("label", floor_id)),
                "order": int(item.get("order", 0) or 0),
                "data_dir": data_dir,
                "map_path": map_path,
                "json_map_path": json_map_path,
                "keyframes_dir": keyframes_dir,
                "ready": ready,
                "reason": None if ready else "Missing map, topology, or SuperPoint keyframes",
            })

    if not catalog:
        catalog.append({
            "id": MOBILE_FLOOR_ID,
            "label": MOBILE_FLOOR_ID,
            "order": 0,
            "data_dir": MOBILE_DATA_DIR,
            "map_path": MOBILE_MAP_PATH,
            "json_map_path": MOBILE_JSON_MAP_PATH,
            "keyframes_dir": MOBILE_DATA_DIR / "keyframes_superpoint",
            "ready": True,
            "reason": None,
        })
    _floor_catalog = sorted(catalog, key=lambda item: item["order"])
    return _floor_catalog


def _get_floor_config(floor_id=None):
    requested = str(floor_id or MOBILE_FLOOR_ID).strip()
    floors = _get_floor_catalog()
    for item in floors:
        if item["id"] == requested:
            return item
    return next((item for item in floors if item["ready"]), floors[0])


def _activate_floor_state(floor_id, localizer):
    """Expose a cached floor graph to navigate_indoor's route service."""
    from services.state import state

    state.current_floor_id = floor_id
    state.floor_graphs[floor_id] = localizer.G
    state.floor_nodes_map[floor_id] = localizer.nodes
    state.graph = localizer.G
    state.nodes = localizer.nodes
    state.localizer = localizer


def _ensure_spatial_gate(localizer, floor_id):
    """Install spatial retrieval for the active cached floor exactly once."""
    global _live_covis, _live_covis_floor_id
    if _live_covis_floor_id == floor_id:
        return
    try:
        from poc_covis import enhanced_retrieval
        enhanced_retrieval.install(localizer, radius=180.0)
        _live_covis = enhanced_retrieval
        _live_covis_floor_id = floor_id
    except Exception as exc:
        print(f"[live] spatial gate unavailable for {floor_id}: {exc}", flush=True)


def _get_live_localizer(floor_id=None):
    """Load and cache navigate_indoor's accelerated localizer per floor."""
    global _live_localizer
    floor = _get_floor_config(floor_id)
    if not floor["ready"]:
        raise RuntimeError(f"Floor {floor['id']} is not ready: {floor['reason']}")
    selected_id = floor["id"]
    if selected_id in _live_localizers:
        localizer = _live_localizers[selected_id]
        _activate_floor_state(selected_id, localizer)
        _ensure_spatial_gate(localizer, selected_id)
        _live_localizer = localizer
        return localizer

    with _live_localizer_lock:
        if selected_id in _live_localizers:
            localizer = _live_localizers[selected_id]
            _activate_floor_state(selected_id, localizer)
            _ensure_spatial_gate(localizer, selected_id)
            _live_localizer = localizer
            return localizer
        import config as navigate_config
        import core.localizer as localizer_module
        from core.localizer import Localizer

        navigate_config.MATCHING_MODE = MOBILE_MATCHING_MODE
        navigate_config.APP_RETRIEVAL_MODE = MOBILE_RETRIEVAL_MODE
        navigate_config.ACCEL_MODE = MOBILE_ACCEL

        if MOBILE_PROFILE not in {"webnav", "webnav_floor5", "floor5"}:
            import networkx as nx
            localizer_module.load_graph = lambda *args, **kwargs: (nx.Graph(), {})

        localizer = Localizer(
            floor_id=selected_id,
            data_dir=floor["data_dir"],
            floor_plan_path=floor["map_path"],
            json_map_path=floor["json_map_path"],
            matching_mode=MOBILE_MATCHING_MODE,
            retrieval_mode=MOBILE_RETRIEVAL_MODE,
        )
        if MOBILE_PROFILE in {"webnav", "webnav_floor5", "floor5"} and MOBILE_ACCEL:
            from services.accel import accelerate_localizer
            accelerate_localizer(localizer)

        from services.state import state
        state.default_floor_id = MOBILE_FLOOR_ID
        state.retrieval_mode = localizer.retrieval_mode
        state.floor_configs[selected_id] = {
            "id": selected_id,
            "label": floor["label"],
            "order": floor["order"],
            "data_dir": str(floor["data_dir"]),
            "map_image": str(floor["map_path"]),
            "graph_json": str(floor["json_map_path"]),
        }
        _activate_floor_state(selected_id, localizer)

        localizer.debug_mode = True
        h_path = floor["data_dir"] / "H_matrix_offset_affine.npy"
        if h_path.exists():
            localizer.H_matrix = np.load(h_path)
        _live_localizers[selected_id] = localizer
        _live_localizer = localizer
        _ensure_spatial_gate(localizer, selected_id)
        return localizer


def _get_poc_ar_v2():
    """Load the validated WebNav poc_ar_arrow v2 renderer lazily."""
    global _poc_ar_v2
    if _poc_ar_v2 is not None:
        return _poc_ar_v2
    with _poc_ar_v2_lock:
        if _poc_ar_v2 is not None:
            return _poc_ar_v2
        # Import only the POC package. The mobile localization backend remains
        # navigate_indoor; this supplies the improved ribbon/caret geometry and
        # PoseStabilizer without importing the WebNav application server.
        if str(WEBNAV_BACKEND_ROOT) not in sys.path:
            sys.path.insert(0, str(WEBNAV_BACKEND_ROOT))
        from poc_ar_arrow.ar_arrow_v2 import PoseStabilizer, build_ar_world_v2
        from app.services.ar_service import get_projector
        _poc_ar_v2 = {
            "PoseStabilizer": PoseStabilizer,
            "build_ar_world_v2": build_ar_world_v2,
            "get_projector": get_projector,
        }
        return _poc_ar_v2


def _serialize_poc_ar_v2(payload):
    """Convert numpy-heavy v2 geometry into a compact JSON payload."""
    if not payload:
        return None

    def points(value):
        return [[round(float(c), 5) for c in point] for point in np.asarray(value)]

    return {
        "K": [float(v) for v in np.asarray(payload["K"]).reshape(-1)],
        "R": [[float(v) for v in row] for row in np.asarray(payload["R"])],
        "t": [float(v) for v in np.asarray(payload["t"]).reshape(-1)],
        "imgWH": [int(v) for v in payload["imgWH"]],
        "metres_per_unit": float(payload.get("metres_per_unit", 1.0)),
        "ribbon_quads": [
            {"points": points(quad), "depth": float(depth)}
            for quad, depth in payload.get("ribbon_quads", [])
        ],
        "ribbon_edges": [points(edge) for edge in payload.get("ribbon_edges", [])],
        "carets": [points(caret) for caret in payload.get("carets", [])],
        "alphas": [float(v) for v in payload.get("alphas", [])],
    }


def _check_token():
    if not TOKEN or request.method == "OPTIONS":
        return None
    supplied = (
        request.args.get("k")
        or request.headers.get("X-Mobile-Token", "")
        or (request.get_json(silent=True) or {}).get("token", "")
    )
    if supplied != TOKEN:
        return jsonify(ok=False, error="bad or missing token"), 403
    return None


app.before_request(_check_token)


def _wrap_angle(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def _finite_or_none(value):
    """Keep NaN/Infinity out of JSON responses consumed by mobile Safari."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _safe_session(session_id: str) -> Path:
    path = (RECORD_ROOT / session_id).resolve()
    if RECORD_ROOT.resolve() not in path.parents:
        raise ValueError("invalid session")
    return path


class MobileSession:
    def __init__(self, session_id: str, user_agent: str = "", destination: str = "", floor_id: str = ""):
        self.session_id = session_id
        self.floor_id = _get_floor_config(floor_id).get("id", MOBILE_FLOOR_ID)
        self.destination = str(destination or "").strip()
        self.lock = threading.Lock()
        self.motion_count = 0
        self.orientation_count = 0
        self.frame_count = 0
        self.last_t_ms = None
        self.last_stats = None
        x0 = np.zeros(STATE_SIZE, dtype=np.float32)
        # Initial position is arbitrary: this POC demonstrates local motion,
        # not global map localization.
        covariance0 = np.diag(np.array([
            *([1.0] * 3), *([0.5] * 3), *([0.7] * 3),
            *([0.08] * 3), *([0.08] * 3),
        ], dtype=np.float32) ** 2)
        self.filter = SquareRootEKF(x0, covariance0)
        self.process_std = np.array([
            *([0.004] * 3), *([0.05] * 3), *([0.004] * 3),
            *([0.001] * 3), *([0.002] * 3),
        ], dtype=np.float32)
        self.attitude_R = np.diag(np.array([0.10, 0.10, 0.18], dtype=np.float32) ** 2)
        self.visual_lock = threading.Lock()
        self.visual_previous_gray = None
        self.visual_tracker = None
        self.visual_index = 0
        self.ar_stabilizer = None
        # POC fusion state.  The existing MegaLoc + SuperPoint/LightGlue +
        # PnP pipeline supplies absolute camera pose; this state keeps that
        # pose in the same frame as the IMU filter and predicts between fixes.
        self.fusion_initialized = False
        self.fusion_localizer = None
        self.fusion_heading_offset_deg = 0.0
        self.visual_fix_count = 0
        self.visual_update_count = 0
        self.visual_status = {
            "mode": "WAITING_FOR_FIRST_FIX",
            "x": None, "y": None, "drift_px": None,
            "localize_attempted": False, "localize_success": False,
        }
        self.path = _safe_session(session_id)
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "frames").mkdir(exist_ok=True)
        self.tracking_path = self.path / "tracking.jsonl"
        (self.path / "meta.json").write_text(json.dumps({
            "session": session_id,
            "started": dt.datetime.now().isoformat(),
            "user_agent": user_agent,
            "floor_id": self.floor_id,
            "destination": self.destination,
            "note": "POC: MegaLoc/SuperPoint/LightGlue/PnP visual pose fused into SquareRootEKF",
        }, indent=2), encoding="utf-8")

    def _fuse_visual_pose(self, localizer, pose: dict, reproj_error=None, inliers=0):
        """Fuse one absolute visual 6DoF pose into the compact SR-EKF POC.

        This is intentionally a small bridge, not a replacement for a
        tightly-coupled VIO front-end.  The visual pipeline already provides
        metric position, rotation and translation in the map frame.  We use
        that as an absolute measurement while IMU propagation runs between
        camera fixes.
        """
        if not isinstance(pose, dict):
            return None
        position = np.asarray(pose.get("position"), dtype=np.float32).reshape(-1)
        euler_deg = np.asarray(pose.get("euler_degrees"), dtype=np.float32).reshape(-1)
        if position.size != 3 or euler_deg.size != 3:
            return None
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(euler_deg)):
            return None

        from poc_sqrtvins.vins_model import wrap_angles
        from utils.heading import normalize_heading_deg

        visual_att = np.deg2rad(euler_deg).astype(np.float32)
        visual_att = wrap_angles(visual_att).astype(np.float32)
        visual_orientation = normalize_heading_deg(90.0 - float(pose.get("theta", 0.0)))

        # The filter starts in an arbitrary local frame in this POC.  Anchor
        # it to the first verified map pose so subsequent IMU prediction and
        # later visual fixes share one metric frame.
        with self.lock:
            if not self.fusion_initialized:
                self.filter.x[POS] = position
                self.filter.x[6:9] = visual_att
                self.filter.x[3:6] = 0.0
                self.fusion_initialized = True
                self.fusion_heading_offset_deg = float(
                    visual_orientation - np.rad2deg(visual_att[2])
                )
                stats = None
            else:
                H = np.zeros((6, STATE_SIZE), dtype=np.float32)
                H[0:3, POS] = np.eye(3, dtype=np.float32)
                H[3:6, ATT] = np.eye(3, dtype=np.float32)
                z = np.concatenate((position, visual_att)).astype(np.float32)

                # Use the current estimate for angle unwrapping; otherwise a
                # yaw transition across +/-pi becomes a fake 360-degree jump.
                predicted_att = self.filter.x[ATT].copy()
                z[3:6] = wrap_angles(z[3:6] - predicted_att) + predicted_att

                try:
                    reproj = float(reproj_error)
                except (TypeError, ValueError):
                    reproj = 0.0
                reproj = max(0.0, reproj)
                inlier_factor = max(0.0, min(1.0, float(inliers) / 40.0))
                pos_std = float(os.environ.get("MOBILE_VISUAL_POS_STD_M", "0.35"))
                att_std_deg = float(os.environ.get("MOBILE_VISUAL_ATT_STD_DEG", "8.0"))
                quality_scale = 1.0 + min(reproj / 10.0, 2.0) + (1.0 - inlier_factor) * 0.75
                measurement_R = np.diag(np.array([
                    *(max(pos_std, 0.05) * quality_scale for _ in range(3)),
                    *(np.deg2rad(max(att_std_deg, 1.0) * quality_scale) for _ in range(3)),
                ], dtype=np.float32) ** 2)
                stats = self.filter.update(
                    z, H, measurement_R, h_x=H @ self.filter.x,
                    robust=True, huber_k=5.0, hard_gate=30.0,
                )
                self.visual_update_count += 1

            self.fusion_localizer = localizer
            self.visual_fix_count += 1
            fused_position = self.filter.x[POS].copy()
            fused_att = self.filter.x[ATT].copy()

        return {
            "position_3d": [float(v) for v in fused_position],
            "attitude_deg": [float(v) for v in np.rad2deg(fused_att)],
            "orientation": float(normalize_heading_deg(
                self.fusion_heading_offset_deg + np.rad2deg(fused_att[2])
            )),
            "initialized": bool(self.fusion_initialized),
            "update_accepted": bool(stats is None or stats.accepted),
            "innovation": float(stats.mahalanobis) if stats is not None else 0.0,
        }

    def _project_fused_xy(self):
        """Project the EKF's map-frame 3D position to the active floor map."""
        if not self.fusion_initialized or self.fusion_localizer is None:
            return None
        try:
            from core.localization import project_to_floor_plan
            xy = project_to_floor_plan(
                self.filter.x[POS].copy(),
                self.fusion_localizer.H_matrix,
                self.fusion_localizer.floor_config,
            )
            if xy is None or len(xy) < 2 or not np.all(np.isfinite(xy[:2])):
                return None
            return [float(xy[0]), float(xy[1])]
        except Exception:
            return None

    def _fused_status(self):
        """Return a light-weight prediction for /api/imu between camera fixes."""
        if not self.fusion_initialized:
            return None
        from utils.heading import normalize_heading_deg

        xy = self._project_fused_xy()
        if xy is None:
            return None
        with self.lock:
            attitude_deg = np.rad2deg(self.filter.x[ATT].copy())
            orientation = normalize_heading_deg(
                self.fusion_heading_offset_deg + float(attitude_deg[2])
            )
        previous = dict(self.visual_status or {})
        previous.update({
            "mode": "SQRTVINS_PREDICT",
            "x": xy[0],
            "y": xy[1],
            "orientation": float(orientation),
            "fused_position_3d": [float(v) for v in self.filter.x[POS]],
            "fused_attitude_deg": [float(v) for v in attitude_deg],
            "fusion_mode": "imu_predict",
            "absolute_fix": False,
            "localize_attempted": False,
            "localize_success": False,
        })
        return previous

    def _propagate_sample(self, sample):
        if isinstance(sample, dict):
            t_ms = float(sample.get("t_ms", 0.0))
            gyro_dps = sample.get("gyro_dps") or [0.0, 0.0, 0.0]
            accel = sample.get("accel_mps2") or [0.0, 0.0, 0.0]
            supplied_dt = sample.get("dt_s")
        else:
            return
        if self.last_t_ms is None:
            dt_s = float(supplied_dt or 1.0 / 60.0)
        else:
            dt_s = (t_ms - self.last_t_ms) / 1000.0
        dt_s = max(1e-4, min(dt_s, 0.1))
        self.last_t_ms = t_ms
        gyro = np.deg2rad(np.asarray(gyro_dps, dtype=np.float32))
        accel = np.asarray(accel, dtype=np.float32)
        if gyro.size != 3 or accel.size != 3 or not np.all(np.isfinite(gyro)) or not np.all(np.isfinite(accel)):
            return
        propagate_filter(self.filter, accel, gyro, dt_s, self.process_std)
        self.motion_count += 1

    def _update_orientation(self, sample):
        if not isinstance(sample, dict):
            return
        # DeviceOrientation: alpha=Z, beta=X, gamma=Y.  This mapping is a
        # practical browser proxy, not a replacement for a quaternion camera
        # model.  Values are converted to the filter's roll/pitch/yaw order.
        alpha = sample.get("alpha")
        beta = sample.get("beta")
        gamma = sample.get("gamma")
        if any(v is None for v in (alpha, beta, gamma)):
            return
        z = np.deg2rad(np.array([float(gamma), float(beta), float(alpha)], dtype=np.float32))
        predicted = self.filter.x[ATT].copy()
        z[2] = predicted[2] + _wrap_angle(z[2] - predicted[2])
        H = np.zeros((3, STATE_SIZE), dtype=np.float32)
        H[:, ATT] = np.eye(3, dtype=np.float32)
        self.last_stats = self.filter.update(z, H, self.attitude_R, robust=True, huber_k=3.0, hard_gate=12.0)
        self.orientation_count += 1

    def ingest(self, motion, orientation):
        with self.lock:
            # Keep the exact browser samples so the intermittent/local-
            # tracking runner can replay this session offline.
            if motion:
                with (self.path / "motion.jsonl").open("a", encoding="utf-8") as fh:
                    for sample in motion:
                        fh.write(json.dumps(sample, separators=(",", ":")) + "\n")
            if orientation:
                with (self.path / "orientation.jsonl").open("a", encoding="utf-8") as fh:
                    for sample in orientation:
                        fh.write(json.dumps(sample, separators=(",", ":")) + "\n")
            for sample in motion or []:
                self._propagate_sample(sample)
            for sample in orientation or []:
                self._update_orientation(sample)
        predicted = self._fused_status()
        if predicted is not None:
            self.visual_status = predicted
        return self.status()

    def status(self):
        stats = self.last_stats
        covariance = self.filter.covariance()
        return {
            "ok": True,
            "session": self.session_id,
            "motion_count": self.motion_count,
            "orientation_count": self.orientation_count,
            "frame_count": self.frame_count,
            "position_local_m": [round(float(v), 4) for v in self.filter.x[:3]],
            "attitude_deg": [round(float(v), 2) for v in np.rad2deg(self.filter.x[ATT])],
            "innovation": round(float(stats.mahalanobis), 3) if stats else None,
            "measurement_weight": round(float(stats.weight), 4) if stats else None,
            "min_cov_eigenvalue": float(np.min(np.linalg.eigvalsh(covariance.astype(np.float64)))),
            "tracking": self.visual_status,
            "fusion": {
                "initialized": bool(self.fusion_initialized),
                "visual_fixes": int(self.visual_fix_count),
                "visual_updates": int(self.visual_update_count),
                "mode": "map_aided_sqrt_ekf" if self.fusion_initialized else "waiting_for_visual_fix",
            },
        }

    def _process_navigate_indoor_frame(self, image: np.ndarray) -> dict | None:
        """Run one frame through navigate_indoor's full absolute pipeline."""
        if MOBILE_PROFILE not in {"webnav", "webnav_floor5", "floor5"}:
            return None

        floor_id = self.floor_id
        started = time.perf_counter()
        try:
            localizer = _get_live_localizer(floor_id)
            result, xy = localizer.localize(image)
        except Exception as exc:
            return {
                "mode": "NAVIGATE_INDOOR_ERROR",
                "localize_success": False,
                "error": str(exc),
                "localize_ms": round((time.perf_counter() - started) * 1000.0, 1),
            }

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if not result.get("success") or xy is None:
            return {
                "mode": "NAVIGATE_INDOOR_LOCALIZE_FAILED",
                "localize_success": False,
                "floor_id": floor_id,
                "method": result.get("method", "unknown"),
                "num_inliers": int(result.get("num_inliers", 0) or 0),
                "num_matches": int(result.get("num_matches", 0) or 0),
                "inlier_ratio": _finite_or_none(result.get("inlier_ratio")),
                "reproj_error": _finite_or_none(result.get("median_reproj_error")),
                "localize_ms": round(elapsed_ms, 1),
                "error": result.get("error") or "Localization failed",
            }

        x, y = float(xy[0]), float(xy[1])
        pose = result.get("pose") or {}
        visual_xy = [x, y]
        fusion = self._fuse_visual_pose(
            localizer,
            pose,
            reproj_error=result.get("median_reproj_error"),
            inliers=int(result.get("num_inliers", 0) or 0),
        )
        fused_xy = self._project_fused_xy()
        if fusion is not None and fused_xy is not None:
            # The fused estimate is the map/UI source of truth.  The raw
            # visual pose is still retained below for the AR projection.
            x, y = fused_xy
        from services.nav_service import compute_navigation_route
        from utils.heading import calculate_direction, normalize_heading_deg

        orientation = (
            float(fusion["orientation"])
            if fusion is not None
            else normalize_heading_deg(90.0 - float(pose.get("theta", 0.0)))
        )
        route_info = None
        path_coords = []
        destination_coords = None
        direction_angle = orientation
        if self.destination:
            route_info = compute_navigation_route(
                floor_id, x, y, self.destination, None
            )
        if route_info:
            path_coords = route_info.get("path_coords") or []
            destination_node = route_info.get("destination_node")
            from services.state import state
            node_data = None
            if state.building_nodes and destination_node in state.building_nodes:
                node_data = state.building_nodes[destination_node]
            elif state.nodes and destination_node in state.nodes:
                node_data = state.nodes[destination_node]
            if node_data is not None:
                node_floor = node_data.get("floor_id", node_data.get("floor"))
                # Single-floor floor5 graph files do not always repeat a
                # floor_id on every node; membership in state.nodes already
                # establishes the active floor in that case.
                if node_floor in (None, floor_id):
                    destination_coords = {
                        "x": float(node_data["x"]),
                        "y": float(node_data["y"]),
                    }
            if destination_coords is None and path_coords:
                # Some single-floor graph exports omit node metadata even
                # though the route endpoint is valid; expose its final point
                # so the mobile UI can still show the WebNav-style D marker.
                last_point = path_coords[-1]
                destination_coords = {
                    "x": float(last_point[0]),
                    "y": float(last_point[1]),
                }
            if path_coords:
                target_x, target_y = path_coords[0]
                for point in path_coords:
                    if len(point) < 2:
                        continue
                    candidate_x, candidate_y = float(point[0]), float(point[1])
                    if math.hypot(candidate_x - x, candidate_y - y) > 1.0:
                        target_x, target_y = candidate_x, candidate_y
                        break
                direction_angle = calculate_direction(x, y, target_x, target_y)

        relative_bearing = (direction_angle - orientation + 180.0) % 360.0 - 180.0
        if relative_bearing > 20.0:
            nav_text = "Turn Right"
        elif relative_bearing < -20.0:
            nav_text = "Turn Left"
        else:
            nav_text = "Straight"

        ar_world = None
        ar_variant = "poc_ar_arrow_v2"
        try:
            ar_v2 = _get_poc_ar_v2()
            projector = ar_v2["get_projector"](floor_id, localizer)
            if self.ar_stabilizer is None and projector is not None:
                self.ar_stabilizer = ar_v2["PoseStabilizer"](
                    alpha=0.24,
                    max_jump_m=1.0,
                    max_turn_deg=25.0,
                    metres_per_unit=projector.metres_per_unit,
                )
            raw_ar_world, _ar_reason = ar_v2["build_ar_world_v2"](
                localizer,
                floor_id,
                pose,
                x,
                y,
                path_coords,
                int(result.get("num_inliers", 0) or 0),
                image_size=(image.shape[1], image.shape[0]),
                reproj_error=result.get("median_reproj_error"),
                stabilizer=self.ar_stabilizer,
            )
            ar_world = _serialize_poc_ar_v2(raw_ar_world)
        except Exception as exc:
            # Localization/navigation remain useful if a frame is not
            # renderable by the stricter AR geometry gates.
            print(f"[live] AR world unavailable: {exc}", flush=True)
            ar_variant = "none"

        return {
            "mode": "NAVIGATE_INDOOR_ABSOLUTE",
            "localize_success": True,
            "floor_id": floor_id,
            "x": x,
            "y": y,
            "visual_x": float(visual_xy[0]),
            "visual_y": float(visual_xy[1]),
            "orientation": float(orientation),
            "direction": float(direction_angle),
            "relative_bearing": float(relative_bearing),
            "nav_text": nav_text,
            "path": path_coords,
            "destination_coords": destination_coords,
            "ar_world": ar_world,
            "ar_variant": ar_variant,
            "fusion": fusion,
            "fusion_mode": "absolute_update" if fusion is not None else "visual_only",
            "method": result.get("method", "unknown"),
            "matching_mode": result.get("matching_mode", getattr(localizer, "matching_mode", None)),
            "retrieval_mode": result.get("retrieval_mode", getattr(localizer, "retrieval_mode", None)),
            "num_inliers": int(result.get("num_inliers", 0) or 0),
            "num_matches": int(result.get("num_matches", 0) or 0),
            "inlier_ratio": _finite_or_none(result.get("inlier_ratio")),
            "reproj_error": _finite_or_none(result.get("median_reproj_error")),
            "localize_ms": round(elapsed_ms, 1),
        }

    def _process_webnav_frame(self, image: np.ndarray) -> dict | None:
        """Use WebNav's absolute localizer/route response when available.

        This is intentionally the primary map pose for the walk POC.  The old
        optical-flow tracker is useful as a fallback, but it must not be the
        source of truth while we are validating the WebNav AR path because its
        pixel drift can move the marker far away from the user.
        """
        if not USE_WEBNAV_API:
            return None
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok:
            return None
        try:
            response = requests.post(
                f"{WEBNAV_API_BASE}/api/live-localize",
                files={"frame": ("mobile.jpg", encoded.tobytes(), "image/jpeg")},
                data={
                    "floor_id": self.floor_id,
                    "destination": self.destination,
                    "destination_floor": "",
                    "auto_floor": "0",
                },
                timeout=float(os.environ.get("MOBILE_WEBNAV_TIMEOUT", "20")),
            )
            payload = response.json()
        except Exception as exc:
            return {"mode": "WEBNAV_UNAVAILABLE", "error": str(exc)}

        if not payload.get("success") or not payload.get("position"):
            return {
                "mode": "WEBNAV_LOCALIZE_FAILED",
                "localize_success": False,
                "error": payload.get("message") or payload.get("error") or "Localization failed",
                "method": payload.get("method"),
                "localize_ms": round(float(payload.get("localize_time", 0.0)) * 1000.0, 1),
            }

        position = payload["position"]
        return {
            "mode": "WEBNAV_ABSOLUTE",
            "x": float(position["x"]),
            "y": float(position["y"]),
            "floor_id": payload.get("floor_id", self.floor_id),
            "orientation": payload.get("orientation"),
            "direction": payload.get("direction"),
            "relative_bearing": payload.get("relative_bearing"),
            "nav_text": payload.get("nav_text"),
            "path": payload.get("path") or [],
            "destination_coords": payload.get("destination_coords"),
            "localize_success": True,
            "method": payload.get("method"),
            "num_inliers": int(payload.get("num_inliers", 0) or 0),
            "num_matches": int(payload.get("num_matches", 0) or 0),
            "inlier_ratio": _finite_or_none(payload.get("inlier_ratio")),
            "reproj_error": _finite_or_none(payload.get("median_reproj_error")),
            "localize_ms": round(float(payload.get("localize_time", 0.0)) * 1000.0, 1),
        }

    def process_frame(self, image: np.ndarray, timestamp_ms: float) -> dict:
        """Use navigate_indoor absolute pose first, with legacy fallbacks."""
        navigate_tracking = self._process_navigate_indoor_frame(image)
        if navigate_tracking and navigate_tracking.get("mode") == "NAVIGATE_INDOOR_ABSOLUTE":
            self.visual_status = navigate_tracking
            return navigate_tracking
        if navigate_tracking is not None:
            # Never turn a failed absolute fix into a drifting optical-flow
            # position on the floor5 walk test.  Keep the marker/AR hidden
            # until the next verified map pose arrives.
            predicted = self._fused_status()
            if predicted is not None:
                predicted["last_visual_status"] = navigate_tracking
                self.visual_status = predicted
                return predicted
            self.visual_status = navigate_tracking
            return navigate_tracking

        webnav_tracking = self._process_webnav_frame(image)
        if webnav_tracking and webnav_tracking.get("mode") == "WEBNAV_ABSOLUTE":
            self.visual_status = webnav_tracking
            return webnav_tracking

        """Run intermittent localizer + continuous map tracking as fallback."""
        from poc_tracking_continue.tracker import ContinuousMapTracker, estimate_flow

        with self.visual_lock:
            if self.visual_tracker is None:
                self.visual_tracker = ContinuousMapTracker(
                    drift_threshold_px=float(os.environ.get("MOBILE_DRIFT_THRESHOLD", "30")),
                    initial_flow_scale=float(os.environ.get("MOBILE_FLOW_MAP_SCALE", "-1.0")),
                )
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            flow = estimate_flow(self.visual_previous_gray, gray)
            self.visual_previous_gray = gray
            timestamp_s = float(timestamp_ms) / 1000.0
            self.visual_tracker.predict(timestamp_s, flow.delta_image, flow.points)
            every = max(int(os.environ.get("MOBILE_LOCALIZE_EVERY", "5")), 1)
            must_fix = (not self.visual_tracker.initialized
                        or self.visual_index % every == 0
                        or flow.points < 8)
            if flow.points < 8:
                self.visual_tracker.request_relocalization()
            absolute = None
            localize_ms = 0.0
            if must_fix:
                started = time.perf_counter()
                try:
                    result, xy = _get_live_localizer(self.floor_id).localize(image)
                except Exception as exc:
                    result, xy = {"success": False, "error": str(exc)}, None
                localize_ms = (time.perf_counter() - started) * 1000.0
                if result.get("success") and xy is not None:
                    absolute = self.visual_tracker.observe_absolute(
                        xy, timestamp_s,
                        inliers=int(result.get("num_inliers", 0) or 0),
                        reproj_error=result.get("median_reproj_error"),
                    )
                    if _live_covis is not None:
                        _live_covis.set_last_position(xy)
                else:
                    absolute = {
                        "mode": "RELOCALIZE_FAILED",
                        "drift_px": None,
                        "inliers": int(result.get("num_inliers", 0) or 0),
                    }
            self.visual_index += 1
            tracking = self.visual_tracker.snapshot(
                absolute.get("drift_px") if absolute else None,
                flow.points,
            )
            if absolute:
                tracking.update({f"absolute_{k}": v for k, v in absolute.items()})
            tracking.update({
                "localize_attempted": bool(must_fix),
                "localize_success": bool(absolute and absolute.get("mode") != "RELOCALIZE_FAILED"),
                "localize_ms": round(localize_ms, 1),
                "flow_points": int(flow.points),
            })
            self.visual_status = tracking
            return tracking

    def process_localize_only(self, image: np.ndarray) -> dict:
        """Run one main poc_hor localization without continuous tracking."""
        with self.visual_lock:
            # A localize-only session must always start with a global search;
            # never inherit the previous mobile session's spatial gate.
            if _live_covis is not None:
                _live_covis.set_last_position(None)
            started = time.perf_counter()
            try:
                result, xy = _get_live_localizer().localize(image)
            except Exception as exc:
                result, xy = {"success": False, "error": str(exc)}, None
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            success = bool(result.get("success") and xy is not None)
            source = "PNP"
            approx_keyframe = None
            approx_score = None
            if not success:
                # The retrieval stage can still identify the nearby keyframe
                # even when geometric verification has too few matches. Use
                # its mapped pose only as a visibly approximate fallback.
                candidates = (result.get("debug_info") or {}).get("retrieved_keyframes") or []
                if candidates:
                    candidate = candidates[0]
                    try:
                        kf_idx = int(candidate["index"])
                        pose = _live_localizer.database["poses"][kf_idx]
                        position = pose.get("position") if isinstance(pose, dict) else None
                        from core import localization as core_localization
                        approx_xy = core_localization.project_to_floor_plan(
                            np.asarray(position, dtype=float),
                            _get_live_localizer(self.floor_id).H_matrix,
                            _get_live_localizer(self.floor_id).floor_config,
                        )
                        if approx_xy is not None and np.all(np.isfinite(approx_xy)):
                            xy = approx_xy
                            approx_keyframe = candidate.get("keyframe_id")
                            approx_score = float(candidate.get("score", 0.0))
                            source = "RETRIEVAL_APPROX"
                    except Exception:
                        pass
            if success:
                x, y = float(xy[0]), float(xy[1])
            else:
                x, y = (float(xy[0]), float(xy[1])) if xy is not None else (None, None)
            tracking = {
                "mode": "MAIN_LOCALIZER_ONLY" if success else ("RETRIEVAL_APPROX" if xy is not None else "LOCALIZE_FAILED"),
                "x": x,
                "y": y,
                "success": success,
                "position_source": source if xy is not None else None,
                "matched_keyframe": approx_keyframe,
                "retrieval_score": approx_score,
                "num_inliers": int(result.get("num_inliers", 0) or 0),
                "reproj_error": _finite_or_none(result.get("median_reproj_error")),
                "localize_ms": round(elapsed_ms, 1),
                "error": result.get("error") if not success else None,
            }
            self.visual_status = tracking
            return tracking


@app.get("/")
def index():
    return send_from_directory(BASE, "mobile.html")


@app.get("/localize")
def localize_page():
    return send_from_directory(BASE, "mobile_localize.html")


@app.get("/api/destinations")
def destinations():
    """Return selectable destinations for the requested floor."""
    floor = _get_floor_config(request.args.get("floor_id"))
    floor_id = floor["id"]
    if floor_id == "hor":
        return jsonify(ok=True, floor=floor_id, destinations=[])
    if not floor["ready"]:
        return jsonify(ok=False, floor=floor_id, destinations=[], error=floor["reason"]), 409
    if floor_id not in _destination_options:
        from core.topology import load_graph
        _graph, nodes = load_graph(floor["json_map_path"], verbose=False)
        choices = []
        seen = set()
        allowed_types = {"room", "elevator", "stairs", "fire_exit", "restroom", "shop", "facility"}
        for node_id, node in nodes.items():
            name = str(node.get("name", "")).strip()
            node_type = str(node.get("type", "")).strip().lower()
            if not name or name in seen or (node_type and node_type not in allowed_types):
                continue
            seen.add(name)
            choices.append({"value": name, "label": name, "type": node_type or "destination"})

        def sort_key(item):
            value = item["label"]
            return (0, int(value)) if value.isdigit() else (1, value.lower())

        _destination_options[floor_id] = sorted(choices, key=sort_key)
    return jsonify(ok=True, floor=floor_id, destinations=_destination_options[floor_id])


@app.get("/api/floors")
def floors():
    """Return floors available to the mobile POC and their readiness."""
    return jsonify(ok=True, default_floor=MOBILE_FLOOR_ID, floors=[
        {
            "id": floor["id"],
            "label": floor["label"],
            "order": floor["order"],
            "ready": floor["ready"],
            "reason": floor["reason"],
        }
        for floor in _get_floor_catalog()
    ])


@app.get("/health")
def health():
    localizer = _live_localizer
    return jsonify(
        ok=True,
        service="sqrtvins-mobile-poc",
        floor=MOBILE_FLOOR_ID,
        floors=[floor["id"] for floor in _get_floor_catalog() if floor["ready"]],
        backend="navigate_indoor" if MOBILE_PROFILE in {"webnav", "webnav_floor5", "floor5"} else "legacy_poc_hor",
        matching_mode=getattr(localizer, "matching_mode", MOBILE_MATCHING_MODE),
        retrieval_mode=getattr(localizer, "retrieval_mode", MOBILE_RETRIEVAL_MODE),
        accelerated=MOBILE_ACCEL,
        webnav_api=WEBNAV_API_BASE if USE_WEBNAV_API else None,
        webnav_proxy=USE_WEBNAV_API,
    )


@app.get("/map.png")
def map_image():
    floor = _get_floor_config(request.args.get("floor_id"))
    mimetype = "image/png" if floor["map_path"].suffix.lower() == ".png" else "image/jpeg"
    return send_file(floor["map_path"], mimetype=mimetype)


@app.post("/api/session/start")
def session_start():
    body = request.get_json(silent=True) or {}
    floor = _get_floor_config(body.get("floor_id"))
    if not floor["ready"]:
        return jsonify(ok=False, error=floor["reason"], floor=floor["id"]), 409
    session_id = dt.datetime.now().strftime("mobile_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    state = MobileSession(
        session_id,
        str(body.get("user_agent", "")),
        str(body.get("destination", "")),
        floor["id"],
    )
    with sessions_lock:
        sessions[session_id] = state
    return jsonify(ok=True, session=session_id)


def _get_session():
    body = request.get_json(silent=True) or {}
    session_id = str(body.get("session", ""))
    with sessions_lock:
        state = sessions.get(session_id)
    return state, body


@app.post("/api/imu")
def imu():
    state, body = _get_session()
    if state is None:
        return jsonify(ok=False, error="unknown session"), 404
    return jsonify(state.ingest(body.get("motion", []), body.get("orientation", [])))


@app.post("/api/frame")
def frame():
    session_id = request.form.get("session", "")
    with sessions_lock:
        state = sessions.get(session_id)
    upload = request.files.get("frame")
    if state is None or upload is None:
        return jsonify(ok=False, error="unknown session or missing frame"), 400
    timestamp_ms = float(request.form.get("t_ms", "0"))
    name = f"{int(timestamp_ms * 1000):014d}_{state.frame_count:06d}.jpg"
    frame_path = state.path / "frames" / name
    upload.save(frame_path)
    image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    with state.lock:
        state.frame_count += 1
        count = state.frame_count
    tracking = state.process_frame(image, timestamp_ms) if image is not None else {
        "mode": "INVALID_FRAME", "localize_attempted": False, "localize_success": False
    }
    with state.tracking_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "frame_count": count, "t_ms": timestamp_ms, "tracking": tracking,
        }, separators=(",", ":")) + "\n")
    return jsonify(ok=True, frame_count=count, tracking=tracking)


@app.post("/api/localize-frame")
def localize_frame():
    """Localize every submitted image with the main poc_hor system only."""
    request_started = time.perf_counter()
    session_id = request.form.get("session", "")
    with sessions_lock:
        state = sessions.get(session_id)
    upload = request.files.get("frame")
    if state is None or upload is None:
        return jsonify(ok=False, error="unknown session or missing frame"), 400
    timestamp_ms = float(request.form.get("t_ms", "0"))
    name = f"{int(timestamp_ms * 1000):014d}_{state.frame_count:06d}.jpg"
    frame_path = state.path / "frames" / name
    upload.save(frame_path)
    image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    with state.lock:
        state.frame_count += 1
        count = state.frame_count
    tracking = state.process_localize_only(image) if image is not None else {
        "mode": "INVALID_FRAME", "success": False,
    }
    tracking["server_total_ms"] = round((time.perf_counter() - request_started) * 1000.0, 1)
    with state.tracking_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "frame_count": count, "t_ms": timestamp_ms,
            "tracking": tracking,
        }, separators=(",", ":")) + "\n")
    return jsonify(ok=True, frame_count=count, tracking=tracking)


@app.get("/api/status/<session_id>")
def status(session_id):
    with sessions_lock:
        state = sessions.get(session_id)
    if state is None:
        return jsonify(ok=False, error="unknown session"), 404
    with state.lock:
        return jsonify(state.status())


@app.post("/api/session/stop")
def session_stop():
    state, _ = _get_session()
    if state is None:
        return jsonify(ok=False, error="unknown session"), 404
    with state.lock:
        result = state.status()
        result["saved_to"] = str(state.path)
        (state.path / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return jsonify(result)


if __name__ == "__main__":
    bind = "127.0.0.1" if os.environ.get("MOBILE_HTTP") == "1" else os.environ.get("MOBILE_BIND", "0.0.0.0")
    print(f"sqrtVINS mobile POC listening on http://{bind}:{PORT}", flush=True)
    app.run(host=bind, port=PORT, debug=False, threaded=True)

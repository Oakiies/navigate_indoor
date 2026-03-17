"""
Flask Backend API for Indoor Navigation System
Handles video upload, frame extraction, localization, and path planning
"""

from flask import Flask, render_template, request, jsonify, send_file, Response, send_from_directory
from flask_cors import CORS
from pathlib import Path
import cv2
import json
import time
import threading
import queue
import os
import math
import socket
import traceback
import numpy as np
from werkzeug.utils import secure_filename
from werkzeug.exceptions import HTTPException

# Import hloc visualization utils
from hloc.utils.viz import plot_images, plot_matches, add_text, cm_RdGn

# Import existing modules
from localize_single import Localizer
import localize_version2 as loc
import build_topology as top
import navigation as nav
from smoothing import KalmanSmoother

app = Flask(__name__, static_folder='static', template_folder='static')
CORS(app)


@app.errorhandler(Exception)
def handle_api_exception(exc):
    """
    Ensure API endpoints always return JSON on errors.
    This prevents frontend JSON parsing failures when Flask would otherwise return HTML.
    """
    if not request.path.startswith('/api/'):
        if isinstance(exc, HTTPException):
            return exc
        raise exc

    if isinstance(exc, HTTPException):
        status_code = int(exc.code or 500)
        message = str(exc.description or 'HTTP error')
    else:
        status_code = 500
        message = str(exc) or 'Internal server error'

    print(f"[ERROR] {request.method} {request.path} -> {status_code}: {message}")
    traceback.print_exc()

    return jsonify({
        'success': False,
        'error': message,
        'status_code': status_code
    }), status_code

# Configuration
UPLOAD_FOLDER = Path('uploads')
TEMP_FRAMES_FOLDER = Path('temp_frames')
MAP_IMAGE = Path('map/floor5.jpg')
JSON_MAP = Path('json_map/floor5.json')
LEGACY_DATA_DIR = Path('map_data/result_floor5_6')
BUILDING_CONFIG_PATH = Path('config/building.json')

UPLOAD_FOLDER.mkdir(exist_ok=True)
TEMP_FRAMES_FOLDER.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

# App-level params (edit here directly)
# Set to 'netvlad' or 'cosplace' to force mode from app.py.
# Set to None to use NAV_RETRIEVAL_MODE env var / localize_version2 default.
RETRIEVAL_MODE_PARAM = 'cosplace'
SERVER_HOST_PARAM = '0.0.0.0'
SERVER_PORT_PARAM = 5000
ENABLE_HTTPS_PARAM = True
APP_DEBUG_PARAM = True
DEV_SSL_BASENAME_PARAM = '.dev_ssl/indoor-navigation'

SUPPORTED_RETRIEVAL_MODES = {'netvlad', 'cosplace'}


def normalize_retrieval_mode(mode):
    value = str(mode or '').strip().lower()
    if value not in SUPPORTED_RETRIEVAL_MODES:
        return 'netvlad'
    return value


APP_RETRIEVAL_MODE = normalize_retrieval_mode(
    RETRIEVAL_MODE_PARAM
    if RETRIEVAL_MODE_PARAM is not None
    else os.getenv('NAV_RETRIEVAL_MODE', getattr(loc, 'RETRIEVAL_BACKBONE', 'netvlad'))
)
loc.RETRIEVAL_BACKBONE = APP_RETRIEVAL_MODE

SERVER_HOST = str(os.getenv('NAV_SERVER_HOST', SERVER_HOST_PARAM or '0.0.0.0')).strip() or '0.0.0.0'
SERVER_PORT = int(os.getenv('NAV_SERVER_PORT', SERVER_PORT_PARAM or 5000))
ENABLE_HTTPS = str(
    os.getenv('NAV_ENABLE_HTTPS', '1' if ENABLE_HTTPS_PARAM else '0')
).strip().lower() in {'1', 'true', 'yes', 'on'}
APP_DEBUG = str(
    os.getenv('NAV_APP_DEBUG', '1' if APP_DEBUG_PARAM else '0')
).strip().lower() in {'1', 'true', 'yes', 'on'}
DEV_SSL_BASENAME = Path(
    os.getenv('NAV_DEV_SSL_BASENAME', DEV_SSL_BASENAME_PARAM)
)

# Global variables
localizer = None
localizers = {}
comparison_localizers = {}
graph = None
nodes = None
floor_graphs = {}
floor_nodes_map = {}
building_config = None
floor_configs = {}
building_graph = None
building_nodes = None
default_floor_id = 'floor5'
current_floor_id = 'floor5'
smoother = None
navigation_state = {
    'active': False,
    'current_position': None,
    'current_orientation': None,
    'current_floor': None,
    'path': [],
    'path_segments': [],
    'destination': None,
    'destination_floor': None,
    'frame_count': 0,
    'total_frames': 0,
    'history': [],
    'debug_mode': False,
    'retrieval_mode': APP_RETRIEVAL_MODE,
    'debug_data': {
        'frames': [],
        'localization_history': []
    },
    'video_filename': None,
    'session_id': None
}

# SSE queue for real-time updates
sse_queue = queue.Queue()


def get_lan_ip():
    """Best-effort LAN IP discovery for sharing URL to mobile devices."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(('8.8.8.8', 80))
        ip = probe.getsockname()[0]
        if ip and ip != '127.0.0.1':
            return ip
    except Exception:
        pass
    finally:
        probe.close()
    return '127.0.0.1'


def can_use_dev_https():
    """Check whether local development HTTPS certificates can be generated."""
    try:
        import cryptography  # noqa: F401
        return True
    except Exception:
        return False


def format_os_error(exc):
    details = str(exc) or exc.__class__.__name__
    extras = []
    winerror = getattr(exc, 'winerror', None)
    errno_value = getattr(exc, 'errno', None)
    if winerror is not None:
        extras.append(f'WinError {winerror}')
    if errno_value is not None and errno_value != winerror:
        extras.append(f'errno {errno_value}')
    if extras:
        return f"{details} ({', '.join(extras)})"
    return details


def can_bind_server(host, port):
    family = socket.AF_INET6 if ':' in str(host) and host != '0.0.0.0' else socket.AF_INET
    probe = socket.socket(family, socket.SOCK_STREAM)
    try:
        probe.bind((host, int(port)))
        return True, None
    except OSError as exc:
        return False, exc
    finally:
        probe.close()


def resolve_server_binding(requested_host, requested_port, max_port_tries=10):
    """
    Find a host/port that the current process can bind before booting Flask.
    This avoids opaque WinError 10013/10048 failures when the default port is blocked.
    """
    normalized_host = str(requested_host or '127.0.0.1').strip() or '127.0.0.1'
    requested_port = int(requested_port)
    candidate_hosts = [normalized_host]

    # If binding to all interfaces is blocked, fall back to loopback so local development still works.
    if normalized_host == '0.0.0.0':
        candidate_hosts.append('127.0.0.1')

    failures = []
    for host in candidate_hosts:
        for port in range(requested_port, requested_port + max_port_tries):
            ok, exc = can_bind_server(host, port)
            if ok:
                fallback_reason = None
                if host != normalized_host or port != requested_port:
                    reason = format_os_error(failures[0][2]) if failures else 'requested socket unavailable'
                    fallback_reason = (
                        f"Requested {normalized_host}:{requested_port} was unavailable ({reason}). "
                        f"Using {host}:{port} instead."
                    )
                return {
                    'host': host,
                    'port': port,
                    'fallback_reason': fallback_reason,
                }
            failures.append((host, port, exc))

    detail_lines = [
        f" - {host}:{port} -> {format_os_error(exc)}"
        for host, port, exc in failures
    ]
    raise OSError(
        "Unable to find a usable server binding.\n"
        + "\n".join(detail_lines)
    )


def prepare_dev_ssl_context(bind_host, lan_ip):
    """
    Create or reuse a persistent self-signed certificate pair in the project
    directory so Flask startup does not depend on writable temp files.
    """
    if not can_use_dev_https():
        return None, 'Missing dependency: cryptography'

    cert_base = DEV_SSL_BASENAME
    cert_file = cert_base.with_suffix('.crt')
    key_file = cert_base.with_suffix('.key')

    try:
        cert_base.parent.mkdir(parents=True, exist_ok=True)
        cert_missing = not cert_file.exists() or cert_file.stat().st_size == 0
        key_missing = not key_file.exists() or key_file.stat().st_size == 0
        if cert_missing or key_missing:
            from werkzeug.serving import make_ssl_devcert

            cert_host = 'localhost'
            if bind_host not in {'0.0.0.0', '127.0.0.1', '::', '::1'}:
                cert_host = bind_host
            elif lan_ip and lan_ip != '127.0.0.1':
                cert_host = lan_ip

            make_ssl_devcert(str(cert_base), host=cert_host)
        return (str(cert_file), str(key_file)), None
    except Exception as exc:
        return None, (
            f"Unable to prepare local HTTPS certificate in {cert_base.parent}: "
            f"{format_os_error(exc)}"
        )


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def normalize_heading_deg(angle):
    return float(angle % 360.0)


def blend_heading_deg(prev_heading, target_heading, alpha):
    """Circular heading blend in degrees."""
    delta = ((float(target_heading) - float(prev_heading) + 180.0) % 360.0) - 180.0
    return normalize_heading_deg(float(prev_heading) + float(alpha) * delta)


def validate_video_file(video_path):
    video_path = Path(video_path)

    if not video_path.exists():
        return False, 'Video file not found', None

    try:
        if video_path.stat().st_size <= 0:
            return False, 'Uploaded video file is empty', None
    except OSError:
        return False, 'Unable to read uploaded video file', None

    capture = cv2.VideoCapture(str(video_path))

    try:
        if not capture.isOpened():
            return False, 'Uploaded video is invalid or incomplete. Please export the file fully before uploading.', None

        success, frame = capture.read()
        if not success or frame is None:
            return False, 'Uploaded video could not be decoded. Please try another file.', None

        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 1.0

        metadata = {
            'fps': float(fps),
            'frame_count': int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        }
        return True, None, metadata
    finally:
        capture.release()


def get_floor_config(floor_id=None):
    selected_floor = floor_id or current_floor_id or default_floor_id

    if selected_floor in floor_configs:
        return floor_configs[selected_floor]

    if floor_configs and default_floor_id in floor_configs:
        return floor_configs[default_floor_id]

    return {
        'id': default_floor_id,
        'label': 'Floor 5',
        'order': 5,
        'map_image': str(MAP_IMAGE),
        'graph_json': str(JSON_MAP),
        'data_dir': str(LEGACY_DATA_DIR)
    }


def get_floor_map_image(floor_id=None):
    return Path(get_floor_config(floor_id)['map_image'])


def get_keyframes_dir(floor_id=None, matching_mode='orb'):
    data_dir = Path(get_floor_config(floor_id)['data_dir'])
    if matching_mode == 'superpoint':
        candidate = data_dir / 'keyframes_superpoint'
        if candidate.exists():
            return candidate
    return data_dir / 'keyframes'


def get_or_create_localizer(floor_id=None):
    global localizer

    floor_config = get_floor_config(floor_id)
    selected_floor = floor_config['id']

    if selected_floor not in localizers:
        localizers[selected_floor] = Localizer(
            floor_id=selected_floor,
            data_dir=floor_config['data_dir'],
            floor_plan_path=floor_config['map_image'],
            json_map_path=floor_config['graph_json'],
            retrieval_mode=APP_RETRIEVAL_MODE
        )

    if selected_floor == current_floor_id:
        localizer = localizers[selected_floor]

    return localizers[selected_floor]




def get_or_create_comparison_localizer(floor_id=None):
    floor_config = get_floor_config(floor_id)
    selected_floor = floor_config['id']

    if selected_floor not in comparison_localizers:
        comparison_localizers[selected_floor] = Localizer(
            floor_id=selected_floor,
            data_dir=floor_config['data_dir'],
            floor_plan_path=floor_config['map_image'],
            json_map_path=floor_config['graph_json'],
            matching_mode='superpoint',
            retrieval_mode=APP_RETRIEVAL_MODE
        )

    return comparison_localizers[selected_floor]


def switch_retrieval_mode(mode):
    global APP_RETRIEVAL_MODE, localizer

    normalized = normalize_retrieval_mode(mode)
    if normalized == APP_RETRIEVAL_MODE:
        return APP_RETRIEVAL_MODE

    APP_RETRIEVAL_MODE = normalized
    loc.RETRIEVAL_BACKBONE = APP_RETRIEVAL_MODE
    navigation_state['retrieval_mode'] = APP_RETRIEVAL_MODE

    # Force re-create localizers with new retrieval model/descriptors.
    localizers.clear()
    comparison_localizers.clear()
    localizer = None

    if current_floor_id:
        try:
            set_active_floor(current_floor_id)
        except Exception as exc:
            print(f"WARN: failed to reinitialize floor localizer after retrieval mode switch: {exc}")

    print(f"[OK] Retrieval mode switched to {APP_RETRIEVAL_MODE}")
    return APP_RETRIEVAL_MODE


def build_debug_localization_entry(slot_name, result, xy_map, localize_time, floor_id):
    debug_info = result.get('debug_info', {}) if isinstance(result, dict) else {}
    pose = result.get('pose', {}) if isinstance(result, dict) else {}
    success = bool(result.get('success')) if isinstance(result, dict) else False

    position = None
    if xy_map is not None:
        position = [float(xy_map[0]), float(xy_map[1])]

    orientation = None
    if pose and pose.get('theta') is not None:
        # Keep debug orientation in the same plotting convention as legacy pipeline.
        orientation = normalize_heading_deg(90 - float(pose['theta']))

    return {
        'slot': slot_name,
        'requested_mode': slot_name,
        'effective_mode': result.get('matching_mode', slot_name) if isinstance(result, dict) else slot_name,
        'success': success,
        'localize_time': float(localize_time),
        'position': position,
        'display_position': position,
        'raw_position': position,
        'orientation': orientation,
        'display_orientation': orientation,
        'num_matches': int(debug_info.get('num_matches', result.get('num_matches', 0) if isinstance(result, dict) else 0) or 0),
        'num_inliers': int(debug_info.get('num_inliers', result.get('num_inliers', 0) if isinstance(result, dict) else 0) or 0),
        'matched_keyframe': result.get('matched_keyframe') if isinstance(result, dict) else None,
        'method': result.get('method', 'Unknown') if isinstance(result, dict) else 'Unknown',
        'retrieved_keyframes': debug_info.get('retrieved_keyframes', []),
        'query_keypoints': debug_info.get('query_keypoints', []),
        'timing': debug_info.get('timing', result.get('timing', {}) if isinstance(result, dict) else {}),
        'floor_id': floor_id
    }


def set_active_floor(floor_id=None):
    global localizer, graph, nodes, current_floor_id

    floor_config = get_floor_config(floor_id)
    selected_floor = floor_config['id']

    if selected_floor not in floor_graphs or selected_floor not in floor_nodes_map:
        floor_graphs[selected_floor], floor_nodes_map[selected_floor] = top.load_graph(
            floor_config['graph_json'],
            verbose=False
        )

    current_floor_id = selected_floor
    localizer = get_or_create_localizer(selected_floor)
    graph = floor_graphs[selected_floor]
    nodes = floor_nodes_map[selected_floor]
    navigation_state['current_floor'] = current_floor_id

    return current_floor_id


def get_floor_list():
    if floor_configs:
        return [
            {
                'id': floor['id'],
                'label': floor.get('label', floor['id']),
                'order': floor.get('order')
            }
            for floor in sorted(floor_configs.values(), key=lambda item: item.get('order', 0))
        ]

    return [{
        'id': default_floor_id,
        'label': 'Floor 5',
        'order': 5
    }]


def _get_mappoint_id_sets_for_localizer(floor_localizer):
    cached_sets = getattr(floor_localizer, '_mappoint_id_sets', None)
    if cached_sets is not None:
        return cached_sets

    mp_sets = []
    for mp_ids in floor_localizer.database.get('mappoint_ids', []):
        if mp_ids is None:
            mp_sets.append(set())
            continue
        arr = np.asarray(mp_ids).reshape(-1)
        if arr.size == 0:
            mp_sets.append(set())
            continue
        valid = arr[arr >= 0]
        mp_sets.append(set(int(value) for value in np.unique(valid)))

    floor_localizer._mappoint_id_sets = mp_sets
    return mp_sets


def _compute_jaccard_similarity(a, b):
    if not a or not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _compute_covisibility_support(floor_localizer, top_indices):
    if top_indices is None or len(top_indices) == 0:
        return 0.0

    mp_sets = _get_mappoint_id_sets_for_localizer(floor_localizer)
    valid_sets = [mp_sets[idx] for idx in top_indices if 0 <= idx < len(mp_sets)]
    if len(valid_sets) < 2:
        return 0.0

    anchor_set = valid_sets[0]
    anchor_scores = [_compute_jaccard_similarity(anchor_set, other_set) for other_set in valid_sets[1:]]
    anchor_support = sum(anchor_scores) / len(anchor_scores) if anchor_scores else 0.0

    pair_scores = []
    for i in range(len(valid_sets)):
        for j in range(i + 1, len(valid_sets)):
            pair_scores.append(_compute_jaccard_similarity(valid_sets[i], valid_sets[j]))
    pair_support = sum(pair_scores) / len(pair_scores) if pair_scores else 0.0

    return (0.7 * anchor_support) + (0.3 * pair_support)


def rank_floor_candidates_for_frame(frame):
    """
    Score the given frame against all enabled floors using each floor's NetVLAD database.
    Re-rank each floor using a small co-visibility consistency bonus based on
    Jaccard overlap of retrieved keyframes' 3D map points.
    Returns a score-sorted list of {floor_id, score}.
    """
    if frame is None or not floor_configs:
        return []

    rankings = []
    for floor_id in sorted(floor_configs.keys(), key=lambda item: floor_configs[item].get('order', 0)):
        try:
            floor_localizer = get_or_create_localizer(floor_id)
            db_descs = floor_localizer.database.get('global_descriptors')

            if floor_localizer.netvlad_model is None or db_descs is None or len(db_descs) == 0:
                continue

            query_desc = loc.extract_global_features(frame, floor_localizer.netvlad_model).reshape(1, -1)
            if floor_localizer.pca_model is not None:
                query_desc = loc.apply_pca(query_desc, floor_localizer.pca_model)
            else:
                query_norms = np.linalg.norm(query_desc, axis=1, keepdims=True)
                query_desc = query_desc / (query_norms + 1e-7)

            sim_scores = np.dot(db_descs, query_desc.flatten())
            if sim_scores.size == 0:
                continue

            top_k = min(5, sim_scores.shape[0])
            top_indices = np.argsort(sim_scores)[::-1][:top_k]
            raw_score = float(sim_scores[top_indices[0]])
            covisibility_score = float(_compute_covisibility_support(floor_localizer, top_indices))
            score = raw_score + (0.08 * covisibility_score)

            rankings.append({
                'floor_id': floor_id,
                'score': score,
                'raw_score': raw_score,
                'covisibility_score': covisibility_score,
                'top_keyframe_ids': [floor_localizer.database['keyframe_ids'][idx] for idx in top_indices]
            })
        except Exception as exc:
            print(f"WARN: start-floor inference failed for {floor_id}: {exc}")

    rankings.sort(key=lambda item: item['score'], reverse=True)
    return rankings


def get_top_floor_candidates(rankings, limit=2):
    candidates = []
    for item in rankings or []:
        floor_id = item.get('floor_id')
        if floor_id and floor_id not in candidates:
            candidates.append(floor_id)
        if len(candidates) >= limit:
            break
    return candidates


def build_floor_hypothesis_candidates(selected_floor, rankings, seed_candidates=None, limit=2):
    candidate_floor_ids = []

    for source in ([selected_floor], get_top_floor_candidates(rankings, limit=limit), seed_candidates or []):
        for floor_id in source:
            if not floor_id or floor_id in candidate_floor_ids:
                continue
            candidate_floor_ids.append(floor_id)
            if len(candidate_floor_ids) >= limit:
                return candidate_floor_ids

    return candidate_floor_ids


def evaluate_floor_hypotheses(frame, rankings, candidate_floor_ids):
    ranking_scores = {
        item['floor_id']: float(item['score'])
        for item in (rankings or [])
        if item.get('floor_id')
    }
    evaluated = {}

    for floor_id in candidate_floor_ids:
        try:
            hypothesis_localizer = get_or_create_localizer(floor_id)
            hypothesis_start = time.time()
            result, xy = hypothesis_localizer.localize(frame)
            localize_time = time.time() - hypothesis_start

            success = bool(result.get('success')) if isinstance(result, dict) else False
            num_inliers = int(result.get('num_inliers', 0) or 0) if isinstance(result, dict) else 0
            num_matches = int(result.get('num_matches', 0) or 0) if isinstance(result, dict) else 0
            retrieval_score = ranking_scores.get(floor_id, 0.0)

            hypothesis_score = retrieval_score * 100.0
            if success:
                hypothesis_score += min(num_inliers, 120) * 2.0
                hypothesis_score += min(num_matches, 300) * 0.05
            else:
                hypothesis_score -= 1000.0

            evaluated[floor_id] = {
                'floor_id': floor_id,
                'result': result,
                'xy': xy,
                'localize_time': localize_time,
                'success': success,
                'num_inliers': num_inliers,
                'num_matches': num_matches,
                'retrieval_score': retrieval_score,
                'hypothesis_score': hypothesis_score
            }
        except Exception as exc:
            print(f"WARN: floor hypothesis evaluation failed for {floor_id}: {exc}")

    if not evaluated:
        return None, {}

    ordered = sorted(
        evaluated.values(),
        key=lambda item: (
            item['success'],
            item['hypothesis_score'],
            item['retrieval_score'],
            item['num_inliers'],
            item['num_matches']
        ),
        reverse=True
    )

    summary = ', '.join(
        f"{item['floor_id']}: ok={item['success']} score={item['hypothesis_score']:.2f} "
        f"(ret={item['retrieval_score']:.4f}, raw={next((r.get('raw_score', 0.0) for r in (rankings or []) if r.get('floor_id') == item['floor_id']), 0.0):.4f}, "
        f"covis={next((r.get('covisibility_score', 0.0) for r in (rankings or []) if r.get('floor_id') == item['floor_id']), 0.0):.4f}, "
        f"inliers={item['num_inliers']}, matches={item['num_matches']})"
        for item in ordered
    )
    print(f"[DEBUG] Top-floor hypothesis check: {summary}")

    return ordered[0], evaluated


def infer_start_floor_from_frame(frame, return_rankings=False):
    """
    Pick the most likely start floor by comparing the frame against
    each floor's NetVLAD database.
    """
    rankings = rank_floor_candidates_for_frame(frame)
    if not rankings:
        fallback_floor = current_floor_id or default_floor_id
        return (fallback_floor, []) if return_rankings else fallback_floor

    best_floor = rankings[0]['floor_id']
    best_score = rankings[0]['score']
    runner_up = rankings[1] if len(rankings) > 1 else None

    best_raw = rankings[0].get('raw_score', best_score)
    best_covis = rankings[0].get('covisibility_score', 0.0)

    if runner_up is not None:
        margin = best_score - runner_up['score']
        print(
            f"[OK] Inferred start floor: {best_floor} (score={best_score:.4f}, raw={best_raw:.4f}, "
            f"covis={best_covis:.4f}, margin={margin:.4f} vs {runner_up['floor_id']})"
        )
    else:
        print(f"[OK] Inferred start floor: {best_floor} (score={best_score:.4f}, raw={best_raw:.4f}, covis={best_covis:.4f})")

    return (best_floor, rankings) if return_rankings else best_floor


def infer_start_floor_from_video(video_path, return_candidates=False):
    """
    Read several early frames and use a small consensus vote instead of trusting
    the very first frame only.
    """
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            fallback_floor = current_floor_id or default_floor_id
            fallback_candidates = [fallback_floor]
            return (fallback_floor, fallback_candidates) if return_candidates else fallback_floor

        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 1.0

        # Sample by timeline (seconds), not frame index, so VFR videos behave correctly.
        sample_period_seconds = 1.0
        next_sample_ts = 0.0
        max_samples = 5
        sample_index = 0
        frame_index = 0
        aggregated_scores = {}
        vote_counts = {}

        while sample_index < max_samples:
            success, frame = capture.read()
            if not success:
                break

            timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            if timestamp_ms is not None and timestamp_ms >= 0:
                timestamp = float(timestamp_ms) / 1000.0
            else:
                timestamp = frame_index / fps
            timestamp = max(0.0, timestamp)

            if timestamp + 1e-6 >= next_sample_ts:
                _, rankings = infer_start_floor_from_frame(frame, return_rankings=True)
                if rankings:
                    top_floor = rankings[0]['floor_id']
                    vote_counts[top_floor] = vote_counts.get(top_floor, 0) + 1
                    for item in rankings:
                        aggregated_scores[item['floor_id']] = aggregated_scores.get(item['floor_id'], 0.0) + float(item['score'])
                sample_index += 1
                next_sample_ts += sample_period_seconds
            frame_index += 1

        if not aggregated_scores:
            fallback_floor = current_floor_id or default_floor_id
            fallback_candidates = [fallback_floor]
            return (fallback_floor, fallback_candidates) if return_candidates else fallback_floor

        def floor_rank_key(floor_id):
            return (
                vote_counts.get(floor_id, 0),
                aggregated_scores.get(floor_id, 0.0)
            )

        sorted_floors = sorted(aggregated_scores.keys(), key=floor_rank_key, reverse=True)
        best_floor = sorted_floors[0]
        top_candidates = sorted_floors[:2]
        summary = ', '.join(
            f"{floor_id}: votes={vote_counts.get(floor_id, 0)} score={aggregated_scores.get(floor_id, 0.0):.4f}"
            for floor_id in sorted_floors
        )
        print(f"[OK] Start-floor consensus: {summary}")
        print(f"[OK] Selected start floor: {best_floor}")
        return (best_floor, top_candidates) if return_candidates else best_floor
    finally:
        capture.release()


def normalize_place_name(name):
    value = str(name or '').strip()
    if '_' in value:
        base, suffix = value.rsplit('_', 1)
        if base and len(suffix) == 1 and suffix.isalpha():
            return base
    return value


def _destination_candidates(node_data, destination_room, floor_id=None):
    if not destination_room:
        return []

    query = str(destination_room).strip()
    query_norm = normalize_place_name(query)
    candidates = []

    for node_id, data in node_data.items():
        node_floor = data.get('floor_id', data.get('floor'))
        if floor_id is not None and node_floor != floor_id:
            continue

        node_name = str(data.get('name', '')).strip()
        if not node_name:
            continue

        node_norm = normalize_place_name(node_name)
        if node_name == query or node_norm == query_norm:
            candidates.append(node_id)

    if candidates:
        return candidates

    # Backward-compatible fallback (partial matching)
    for node_id, data in node_data.items():
        node_floor = data.get('floor_id', data.get('floor'))
        if floor_id is not None and node_floor != floor_id:
            continue
        node_name = str(data.get('name', '')).strip()
        if query and query in node_name:
            candidates.append(node_id)

    return candidates


def _route_total_cost(graph_obj, node_data, user_x, user_y, start_node, path):
    if start_node is None or not path:
        return float('inf')

    start_data = node_data.get(start_node)
    if not start_data:
        return float('inf')

    user_to_start = math.hypot(float(user_x) - float(start_data['x']), float(user_y) - float(start_data['y']))
    path_cost = 0.0
    for src, dst in zip(path, path[1:]):
        if graph_obj.has_edge(src, dst):
            path_cost += float(graph_obj[src][dst].get('weight', 1.0))
        else:
            src_data = node_data.get(src)
            dst_data = node_data.get(dst)
            if src_data and dst_data:
                path_cost += math.hypot(float(dst_data['x']) - float(src_data['x']), float(dst_data['y']) - float(src_data['y']))

    return user_to_start + path_cost


def resolve_destination_node(destination_room, destination_floor=None, current_floor=None):
    target_floor = destination_floor or current_floor

    if building_nodes:
        candidates = _destination_candidates(building_nodes, destination_room, floor_id=target_floor)
        if candidates:
            dest_node = candidates[0]
            return dest_node, building_nodes[dest_node]

    if nodes:
        candidates = _destination_candidates(nodes, destination_room)
        if candidates:
            dest_node = candidates[0]
            return dest_node, nodes[dest_node]

    return None, None


def compute_navigation_route(start_floor, x, y, destination_room, destination_floor=None):
    active_floor = start_floor or current_floor_id or default_floor_id

    if building_graph is not None and building_nodes:
        start_floor_nodes = nav.get_nodes_for_floor(building_nodes, active_floor)
        target_floor = destination_floor or active_floor
        dest_candidates = _destination_candidates(building_nodes, destination_room, floor_id=target_floor)

        best_route = None
        for dest_node in dest_candidates:
            start_node, full_path = nav.find_best_start_node(
                building_graph,
                start_floor_nodes,
                x,
                y,
                dest_node,
                top_k=3
            )

            if not full_path:
                continue

            total_cost = _route_total_cost(building_graph, building_nodes, x, y, start_node, full_path)
            if best_route is None or total_cost < best_route['cost']:
                best_route = {
                    'cost': total_cost,
                    'start_node': start_node,
                    'destination_node': dest_node,
                    'full_path': full_path
                }

        if start_floor_nodes and best_route is not None:
            start_node = best_route['start_node']
            dest_node = best_route['destination_node']
            full_path = best_route['full_path']

            segments = nav.split_path_by_floor(building_nodes, full_path)
            current_segment = next((segment for segment in segments if segment['floor_id'] == active_floor), None)
            path_coords = current_segment['coords'] if current_segment else []

            next_transition = None
            for index, segment in enumerate(segments):
                if segment['floor_id'] == active_floor and index + 1 < len(segments):
                    next_transition = {
                        'from_floor': active_floor,
                        'to_floor': segments[index + 1]['floor_id'],
                        'from_node': segment['path'][-1],
                        'to_node': segments[index + 1]['path'][0]
                    }
                    break

            return {
                'start_node': start_node,
                'destination_node': dest_node,
                'path_coords': path_coords,
                'full_path': full_path,
                'segments': segments,
                'next_transition': next_transition
            }

    if graph is None or nodes is None:
        return None

    dest_candidates = _destination_candidates(nodes, destination_room)
    if not dest_candidates:
        return None

    best_route = None
    for dest_node in dest_candidates:
        start_node, best_path = nav.find_best_start_node(graph, nodes, x, y, dest_node, top_k=3)
        if not best_path:
            continue
        total_cost = _route_total_cost(graph, nodes, x, y, start_node, best_path)
        if best_route is None or total_cost < best_route['cost']:
            best_route = {
                'cost': total_cost,
                'start_node': start_node,
                'destination_node': dest_node,
                'best_path': best_path
            }

    if best_route is None:
        return None

    start_node = best_route['start_node']
    dest_node = best_route['destination_node']
    best_path = best_route['best_path']

    path_coords = nav.get_path_coordinates(nodes, best_path)
    return {
        'start_node': start_node,
        'destination_node': dest_node,
        'path_coords': path_coords,
        'full_path': best_path,
        'segments': [{
            'floor_id': active_floor,
            'path': best_path,
            'coords': path_coords
        }],
        'next_transition': None
    }


def initialize_system():
    """Initialize localization and navigation systems"""
    global localizer, graph, nodes, smoother
    global building_config, floor_configs, building_graph, building_nodes
    global default_floor_id, current_floor_id
    
    if localizer is not None:
        print("⚠ System already initialized. Skipping...")
        return
        
    print("Initializing Indoor Navigation System...")
    print(f"[OK] Retrieval mode: {APP_RETRIEVAL_MODE}")
    
    if BUILDING_CONFIG_PATH.exists():
        building_config = top.load_building_config(str(BUILDING_CONFIG_PATH))
        enabled_floors = top.get_enabled_floors(building_config)
        floor_configs = {floor['id']: floor for floor in enabled_floors}

        if enabled_floors:
            requested_default = building_config.get('default_floor')
            if requested_default in floor_configs:
                default_floor_id = requested_default
            else:
                default_floor_id = enabled_floors[0]['id']

            current_floor_id = default_floor_id
            building_graph, building_nodes, _ = top.load_building_graph(str(BUILDING_CONFIG_PATH), verbose=False)
            print(f"[OK] Building config loaded: {len(enabled_floors)} floors, {building_graph.number_of_nodes()} merged nodes")

    set_active_floor(current_floor_id)
    print(f"[OK] Localizer initialized for {current_floor_id}")
    print(f"[OK] Topology loaded: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    if nodes:
        print(f"[OK] Nodes keys: {list(nodes.keys())[:5]}... (total {len(nodes)})")
    else:
        print("WARN: Nodes list is empty!")
        
    # Initialize Kalman smoother
    smoother = KalmanSmoother(min_init_frames=3)
    print("[OK] Kalman Smoother initialized")
    
    print("System ready!")


def extract_frames_from_video(video_path, interval_seconds=2):
    """
    Extract frames from video at specified interval
    
    Args:
        video_path: Path to video file
        interval_seconds: Extract one frame every N seconds
        
    Yields:
        (frame_number, frame_image, timestamp)
    """
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 1.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval_seconds = max(0.05, float(interval_seconds))

    print(f"Video: {fps:.2f} FPS, {total_frames} frames")
    print(f"Extracting 1 frame every {interval_seconds} seconds (timeline-based sampling)")
    
    frame_number = 0
    extracted_count = 0
    next_sample_ts = 0.0
    
    while True:
        read_start = time.time()
        ret, frame = cap.read()
        read_time = time.time() - read_start
        
        if not ret:
            break
        
        timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if timestamp_ms is not None and timestamp_ms >= 0:
            timestamp = float(timestamp_ms) / 1000.0
        else:
            timestamp = frame_number / fps
        timestamp = max(0.0, timestamp)

        # Extract by timeline to support VFR videos from mobile apps.
        if timestamp + 1e-6 >= next_sample_ts:
            yield (extracted_count, frame, timestamp, read_time)
            extracted_count += 1
            while next_sample_ts <= timestamp + 1e-6:
                next_sample_ts += interval_seconds
        
        frame_number += 1
    
    cap.release()
    print(f"Extracted {extracted_count} frames from video")


def process_navigation(video_path, origin_room, destination_room, interval_seconds, debug_mode=False, session_id=None, start_floor=None, destination_floor=None):
    """
    Process navigation from video
    Runs in background thread and sends updates via SSE
    """
    global navigation_state
    
    try:
        is_valid_video, video_error, _ = validate_video_file(video_path)
        if not is_valid_video:
            sse_queue.put({
                'type': 'error',
                'message': video_error
            })
            navigation_state['active'] = False
            return

        navigation_state['active'] = True
        navigation_state['frame_count'] = 0
        navigation_state['debug_mode'] = debug_mode
        
        if debug_mode:
            navigation_state['debug_data'] = {
                'frames': [],
                'localization_history': [],
                'comparison_modes': ['orb', 'superpoint'],
                'baseline_mode': 'orb'
            }
        
        # Performance Tracking
        total_start_time = time.time()
        frame_times = []
        yaw_bias_deg = 0.0
        yaw_bias_samples = []
        last_xy_for_heading = None
        last_display_heading = None
        # Keep hold window short enough to avoid stale position perception.
        visual_hold_max_seconds = max(4.0, float(interval_seconds) * 2.5)
        last_visual_fix = None
        lost_streak = 0
        last_hold_warning_frame = -999
        
        auto_floor_detection = start_floor is None
        if auto_floor_detection:
            selected_floor, seed_floor_candidates = infer_start_floor_from_video(video_path, return_candidates=True)
        else:
            selected_floor = start_floor
            seed_floor_candidates = [selected_floor]

        selected_floor = set_active_floor(selected_floor)
        localizer_ref = localizer
        seed_floor_candidates = build_floor_hypothesis_candidates(selected_floor, [], seed_floor_candidates, limit=2)
        auto_floor_vote_streak = {}
        auto_floor_rechecks = 0
        navigation_state['current_floor'] = selected_floor
        navigation_state['destination_floor'] = destination_floor or selected_floor

        # Find destination node
        dest_node, dest_data = resolve_destination_node(
            destination_room,
            navigation_state['destination_floor'],
            selected_floor
        )
        if not dest_node:
            sse_queue.put({
                'type': 'error',
                'message': f'ไม่พบห้อง {destination_room}'
            })
            navigation_state['active'] = False
            return
        
        navigation_state['destination'] = destination_room
        navigation_state['video_filename'] = video_path.name
        navigation_state['history'] = []
        navigation_state['path_segments'] = []
        
        # Reset Kalman smoother for this run.
        global smoother
        smoother = KalmanSmoother(min_init_frames=3)
        
        # Send start event
        print(f"DEBUG: Start event sent for {destination_room}")
        sse_queue.put({
            'type': 'start',
            'destination': destination_room,
            'current_floor': selected_floor,
            'destination_floor': navigation_state['destination_floor'],
            'retrieval_mode': APP_RETRIEVAL_MODE,
            'destination_coords': (
                {'x': dest_data['x'], 'y': dest_data['y']}
                if dest_data and dest_data.get('floor_id', selected_floor) == selected_floor
                else None
            )
        })
        
        localizer_ref.debug_mode = debug_mode
        comparison_localizer_ref = None
        if debug_mode:
            comparison_localizer_ref = get_or_create_comparison_localizer(selected_floor)
            comparison_localizer_ref.debug_mode = True
        
        # Process each frame
        print(f"DEBUG: Starting frame extraction...")
        frame_counter = 0
        for frame_idx, frame, timestamp, read_time in extract_frames_from_video(video_path, interval_seconds):
            if session_id is not None and navigation_state.get('session_id') != session_id:
                print("DEBUG: Navigation stopped because a new session started")
                break
                
            print(f"DEBUG: Processing frame {frame_idx}")
            frame_counter += 1
            if not navigation_state['active']:
                print("DEBUG: Navigation stopped manually")
                break

            loop_start = time.time()
            prefetched_localization = None
            if auto_floor_detection and auto_floor_rechecks < 3:
                rankings = rank_floor_candidates_for_frame(frame)
                hypothesis_candidates = build_floor_hypothesis_candidates(
                    selected_floor,
                    rankings,
                    seed_floor_candidates,
                    limit=2
                )
                if len(hypothesis_candidates) > 1:
                    best_hypothesis, evaluated_hypotheses = evaluate_floor_hypotheses(frame, rankings, hypothesis_candidates)
                    if best_hypothesis is not None:
                        preferred_floor = best_hypothesis['floor_id']
                        preferred_score = best_hypothesis['hypothesis_score']
                        current_hypothesis = evaluated_hypotheses.get(selected_floor)
                        current_score = current_hypothesis['hypothesis_score'] if current_hypothesis else float('-inf')
                        score_margin = preferred_score - current_score

                        if preferred_floor != selected_floor and score_margin >= 15.0:
                            auto_floor_vote_streak[preferred_floor] = auto_floor_vote_streak.get(preferred_floor, 0) + 1
                            print(f"[WARN] Early top-2 check prefers {preferred_floor} over {selected_floor} (margin={score_margin:.2f}, streak={auto_floor_vote_streak[preferred_floor]})")
                            if auto_floor_vote_streak[preferred_floor] >= 2:
                                selected_floor = set_active_floor(preferred_floor)
                                localizer_ref = localizer
                                seed_floor_candidates = build_floor_hypothesis_candidates(selected_floor, rankings, seed_floor_candidates, limit=2)
                                if debug_mode:
                                    comparison_localizer_ref = get_or_create_comparison_localizer(selected_floor)
                                    comparison_localizer_ref.debug_mode = True
                                navigation_state['current_floor'] = selected_floor
                                auto_floor_vote_streak = {}
                                print(f"[OK] Auto-corrected start floor to {selected_floor}")
                        else:
                            auto_floor_vote_streak = {}

                        prefetched_localization = evaluated_hypotheses.get(selected_floor)
                auto_floor_rechecks += 1

            # Localize frame directly (No disk I/O!)
            if prefetched_localization is not None:
                result = prefetched_localization['result']
                xy = prefetched_localization['xy']
                localize_time = prefetched_localization['localize_time']
            else:
                result, xy = localizer_ref.localize(frame)
                localize_time = time.time() - loop_start

            debug_comparisons = None
            
            if debug_mode:
                debug_comparisons = {
                    'orb': build_debug_localization_entry('orb', result, xy, localize_time, selected_floor)
                }
                if comparison_localizer_ref is not None:
                    comparison_start = time.time()
                    comparison_result, comparison_xy = comparison_localizer_ref.localize(frame)
                    comparison_time = time.time() - comparison_start
                    debug_comparisons['superpoint'] = build_debug_localization_entry(
                        'superpoint', comparison_result, comparison_xy, comparison_time, selected_floor
                    )
            
            if result['success']:
                raw_x, raw_y = xy
                num_inliers = result.get('num_inliers', 0)
                
                # Get raw orientation
                raw_orientation_deg = result['pose'].get('theta', 0) if result.get('pose') else 0
                # Convert to navigation frame (matches 90 - raw logic)
                pnp_heading_deg = normalize_heading_deg(90 - raw_orientation_deg)

                # Learn a small yaw bias from motion consistency.
                move_dist = 0.0
                if last_xy_for_heading is not None:
                    dx_m = raw_x - last_xy_for_heading[0]
                    dy_m = raw_y - last_xy_for_heading[1]
                    move_dist = math.hypot(dx_m, dy_m)
                    if move_dist >= 3.0:
                        motion_heading_deg = normalize_heading_deg(math.degrees(math.atan2(dy_m, dx_m)))
                        delta = ((motion_heading_deg - pnp_heading_deg + 180.0) % 360.0) - 180.0
                        if abs(delta) <= 140.0:
                            yaw_bias_samples.append(delta)
                            if len(yaw_bias_samples) > 15:
                                yaw_bias_samples.pop(0)
                            yaw_bias_deg = float(np.median(yaw_bias_samples))

                measured_heading = normalize_heading_deg(pnp_heading_deg + yaw_bias_deg)
                smooth_res = smoother.update(raw_x, raw_y, timestamp, num_inliers, measured_heading=measured_heading)
                if len(smooth_res) == 2:
                    x, y = smooth_res
                    target_orientation = measured_heading
                else:
                    x, y, _smooth_heading = smooth_res
                    target_orientation = measured_heading

                if x is None:
                    sse_queue.put({
                        'type': 'status',
                        'message': 'Stabilizing localization...'
                    })
                    print(f"Frame {frame_idx}: Stabilizing...")
                    continue

                # Apply light heading smoothing for display stability.
                if last_display_heading is None:
                    orientation = target_orientation
                else:
                    heading_delta = abs(((target_orientation - last_display_heading + 180.0) % 360.0) - 180.0)
                    if heading_delta >= 30.0:
                        heading_alpha = 0.85
                    elif heading_delta >= 15.0:
                        heading_alpha = 0.65
                    else:
                        heading_alpha = 0.45
                    orientation = blend_heading_deg(last_display_heading, target_orientation, heading_alpha)
                last_display_heading = orientation

                last_xy_for_heading = (raw_x, raw_y)
                last_visual_fix = {
                    'x': float(x),
                    'y': float(y),
                    'orientation': float(orientation),
                    'timestamp': float(timestamp),
                    'floor_id': selected_floor,
                    'yaw_bias': float(yaw_bias_deg)
                }
                lost_streak = 0
                print(
                    f"  [Smooth] Pos:({raw_x:.1f},{raw_y:.1f})->({x:.1f},{y:.1f}), "
                    f"Yaw:{pnp_heading_deg:.1f}->{orientation:.1f} bias={yaw_bias_deg:.1f} move={move_dist:.1f}"
                )
                
                # Collect debug data
                if debug_mode and 'debug_info' in result:
                    # Save query frame to temp folder for visualization
                    frame_filename = f"query_{frame_idx:04d}.jpg"
                    frame_full_path = Path(TEMP_FRAMES_FOLDER) / frame_filename
                    cv2.imwrite(str(frame_full_path), frame)
                    frame_path = frame_filename
                    
                    if debug_comparisons and 'orb' in debug_comparisons:
                        debug_comparisons['orb']['display_position'] = [float(x), float(y)]
                        debug_comparisons['orb']['display_orientation'] = float(orientation)
                        debug_comparisons['orb']['smoothed_position'] = [float(x), float(y)]
                        debug_comparisons['orb']['smoothed_orientation'] = float(orientation)
                    
                    debug_frame_data = {
                        'frame_idx': frame_idx,
                        'timestamp': timestamp,
                        'frame_path': frame_path,
                        'localize_time': float(localize_time),
                        'position': (float(x), float(y)),
                        'raw_position': (float(raw_x), float(raw_y)),
                        'retrieved_keyframes': result['debug_info'].get('retrieved_keyframes', []),
                        'query_keypoints': result['debug_info'].get('query_keypoints', []),
                        'num_matches': result['debug_info'].get('num_matches', result.get('num_matches', 0)),
                        'num_inliers': result['debug_info'].get('num_inliers', num_inliers),
                        'inlier_ratio': result['debug_info'].get('inlier_ratio', result.get('inlier_ratio')),
                        'median_reproj_error': result['debug_info'].get('median_reproj_error', result.get('median_reproj_error')),
                        'matched_keyframe': result.get('matched_keyframe'),
                        'method': result.get('method', 'Unknown'),
                        'orientation': float(orientation),
                        'yaw_bias': float(yaw_bias_deg),
                        'current_floor': selected_floor,
                        'comparison_modes': ['orb', 'superpoint'],
                        'comparisons': debug_comparisons or {},
                        'localization': {'x': float(x), 'y': float(y), 'method': result.get('method', 'Unknown')}
                    }
                    navigation_state['debug_data']['frames'].append(debug_frame_data)
                    navigation_state['debug_data']['localization_history'].append((float(x), float(y)))
                
                navigation_state['current_position'] = {'x': x, 'y': y}
                
                # Get orientation (Already calculated above)
                navigation_state['current_orientation'] = orientation
                
                route_info = compute_navigation_route(
                    selected_floor,
                    x,
                    y,
                    destination_room,
                    navigation_state['destination_floor']
                )
                
                if route_info:
                    path_coords = route_info['path_coords']
                    navigation_state['path'] = path_coords
                    navigation_state['path_segments'] = route_info['segments']
                    destination_coords = None
                    destination_node_id = route_info.get('destination_node')
                    if destination_node_id:
                        if building_nodes and destination_node_id in building_nodes:
                            destination_data = building_nodes[destination_node_id]
                        elif nodes and destination_node_id in nodes:
                            destination_data = nodes[destination_node_id]
                        else:
                            destination_data = None

                        if destination_data is not None:
                            destination_floor_id = destination_data.get('floor_id', destination_data.get('floor'))
                            if destination_floor_id == selected_floor:
                                destination_coords = {
                                    'x': float(destination_data['x']),
                                    'y': float(destination_data['y'])
                                }
                    navigation_state['destination_coords'] = destination_coords
                    
                    if len(path_coords) > 0:
                        # Target the first node in the optimal path
                        # (The optimal path logic already decides whether we start at N1 or N2)
                        target_x, target_y = path_coords[0]
                        
                        # [REMOVED] Look-ahead Logic - "find_best_start_node" handles this more robustly.

                        direction_angle = calculate_direction(x, y, target_x, target_y)
                    else:
                        direction_angle = orientation
                    
                    frame_total_time = time.time() - loop_start
                    frame_times.append(frame_total_time)
                    
                    record = {
                        'frame': frame_idx,
                        'timestamp': timestamp,
                        'x': x,
                        'y': y,
                        'raw_x': raw_x,
                        'raw_y': raw_y,
                        'orientation': orientation,
                        'yaw_bias': float(yaw_bias_deg),
                        'path': path_coords,
                        'current_floor': selected_floor,
                        'destination_floor': navigation_state['destination_floor'],
                        'destination_coords': destination_coords,
                        'path_segments': route_info['segments'],
                        'next_transition': route_info['next_transition'],
                        'method': result.get('method', 'unknown'),
                        'tracking_mode': 'visual_fix',
                        'processing_time': frame_total_time
                    }
                    navigation_state['history'].append(record)
                    
                    sse_queue.put({
                        'type': 'update',
                        'frame': frame_idx,
                        'timestamp': timestamp,
                        'server_timestamp': loop_start * 1000,
                        'position': {'x': x, 'y': y},
                        'raw_position': {'x': raw_x, 'y': raw_y},
                        'orientation': orientation,
                        'yaw_bias': float(yaw_bias_deg),
                        'current_floor': selected_floor,
                        'destination_floor': navigation_state['destination_floor'],
                        'destination_coords': destination_coords,
                        'direction': direction_angle,
                        'relative_bearing': (direction_angle - orientation + 180) % 360 - 180,  # [NEW] For AR Arrow
                        'path': path_coords,
                        'path_segments': route_info['segments'],
                        'next_transition': route_info['next_transition'],
                        'extract_time': read_time,
                        'localize_time': localize_time,
                        'processing_time': frame_total_time,
                        'method': result.get('method', 'unknown'),
                        'tracking_mode': 'visual_fix',
                        'history_length': len(navigation_state['history'])
                    })
                else:
                    sse_queue.put({
                        'type': 'warning',
                        'message': f'ไม่พบเส้นทางไปยัง {destination_room}'
                    })
            else:
                lost_streak += 1
                hold_age = None
                can_hold = False
                if last_visual_fix is not None:
                    hold_age = float(timestamp) - float(last_visual_fix.get('timestamp', timestamp))
                    can_hold = hold_age <= visual_hold_max_seconds

                if can_hold:
                    held_x = float(last_visual_fix['x'])
                    held_y = float(last_visual_fix['y'])
                    held_orientation = float(last_visual_fix['orientation'])
                    held_floor = last_visual_fix.get('floor_id', selected_floor)
                    last_display_heading = held_orientation

                    navigation_state['current_position'] = {'x': held_x, 'y': held_y}
                    navigation_state['current_orientation'] = held_orientation
                    navigation_state['current_floor'] = held_floor

                    route_info = compute_navigation_route(
                        held_floor,
                        held_x,
                        held_y,
                        destination_room,
                        navigation_state['destination_floor']
                    )

                    destination_coords = None
                    path_coords = []
                    segments = []
                    next_transition = None
                    direction_angle = held_orientation

                    if route_info:
                        path_coords = route_info['path_coords']
                        segments = route_info['segments']
                        next_transition = route_info['next_transition']
                        navigation_state['path'] = path_coords
                        navigation_state['path_segments'] = segments

                        destination_node_id = route_info.get('destination_node')
                        if destination_node_id:
                            if building_nodes and destination_node_id in building_nodes:
                                destination_data = building_nodes[destination_node_id]
                            elif nodes and destination_node_id in nodes:
                                destination_data = nodes[destination_node_id]
                            else:
                                destination_data = None

                            if destination_data is not None:
                                destination_floor_id = destination_data.get('floor_id', destination_data.get('floor'))
                                if destination_floor_id == held_floor:
                                    destination_coords = {
                                        'x': float(destination_data['x']),
                                        'y': float(destination_data['y'])
                                    }
                        navigation_state['destination_coords'] = destination_coords

                        if len(path_coords) > 0:
                            target_x, target_y = path_coords[0]
                            direction_angle = calculate_direction(held_x, held_y, target_x, target_y)

                    frame_total_time = time.time() - loop_start
                    frame_times.append(frame_total_time)

                    record = {
                        'frame': frame_idx,
                        'timestamp': timestamp,
                        'x': held_x,
                        'y': held_y,
                        'raw_x': None,
                        'raw_y': None,
                        'orientation': held_orientation,
                        'yaw_bias': float(last_visual_fix.get('yaw_bias', yaw_bias_deg)),
                        'path': path_coords,
                        'current_floor': held_floor,
                        'destination_floor': navigation_state['destination_floor'],
                        'destination_coords': destination_coords,
                        'path_segments': segments,
                        'next_transition': next_transition,
                        'method': 'HOLD_LAST_FIX',
                        'tracking_mode': 'hold_last_fix',
                        'hold_age': hold_age,
                        'processing_time': frame_total_time
                    }
                    navigation_state['history'].append(record)

                    sse_queue.put({
                        'type': 'update',
                        'frame': frame_idx,
                        'timestamp': timestamp,
                        'server_timestamp': loop_start * 1000,
                        'position': {'x': held_x, 'y': held_y},
                        'raw_position': None,
                        'orientation': held_orientation,
                        'yaw_bias': float(last_visual_fix.get('yaw_bias', yaw_bias_deg)),
                        'current_floor': held_floor,
                        'destination_floor': navigation_state['destination_floor'],
                        'destination_coords': destination_coords,
                        'direction': direction_angle,
                        'relative_bearing': (direction_angle - held_orientation + 180) % 360 - 180,
                        'path': path_coords,
                        'path_segments': segments,
                        'next_transition': next_transition,
                        'extract_time': read_time,
                        'localize_time': localize_time,
                        'processing_time': frame_total_time,
                        'method': 'HOLD_LAST_FIX',
                        'tracking_mode': 'hold_last_fix',
                        'hold_age': hold_age,
                        'history_length': len(navigation_state['history'])
                    })

                    if frame_idx - last_hold_warning_frame >= 5:
                        sse_queue.put({
                            'type': 'warning',
                            'message': 'กำลังใช้ตำแหน่งล่าสุดชั่วคราว กรุณายกกล้องขึ้นมาอีกครั้งเพื่อยืนยันตำแหน่ง'
                        })
                        last_hold_warning_frame = frame_idx

                    print(f"Frame {frame_idx}: hold-last-fix age={hold_age:.1f}s streak={lost_streak}")
                    navigation_state['frame_count'] = frame_idx + 1
                    total_loop_time = time.time() - loop_start
                    print(f"Frame {frame_idx}: Processed in {total_loop_time:.4f}s")
                    time.sleep(0.01)
                    continue

                if debug_mode and 'debug_info' in result:
                    frame_filename = f"query_{frame_idx:04d}.jpg"
                    frame_full_path = Path(TEMP_FRAMES_FOLDER) / frame_filename
                    cv2.imwrite(str(frame_full_path), frame)
                    debug_frame_data = {
                        'frame_idx': frame_idx,
                        'timestamp': timestamp,
                        'frame_path': frame_filename,
                        'localize_time': float(localize_time),
                        'position': None,
                        'raw_position': None,
                        'retrieved_keyframes': result['debug_info'].get('retrieved_keyframes', []),
                        'query_keypoints': result['debug_info'].get('query_keypoints', []),
                        'num_matches': result['debug_info'].get('num_matches', result.get('num_matches', 0)),
                        'num_inliers': result['debug_info'].get('num_inliers', result.get('num_inliers', 0)),
                        'inlier_ratio': result['debug_info'].get('inlier_ratio', result.get('inlier_ratio')),
                        'median_reproj_error': result['debug_info'].get('median_reproj_error', result.get('median_reproj_error')),
                        'matched_keyframe': result.get('matched_keyframe'),
                        'method': result.get('method', 'Unknown'),
                        'orientation': None,
                        'current_floor': selected_floor,
                        'comparison_modes': ['orb', 'superpoint'],
                        'comparisons': debug_comparisons or {},
                        'localization': None
                    }
                    navigation_state['debug_data']['frames'].append(debug_frame_data)
                sse_queue.put({
                    'type': 'error',
                    'frame': frame_idx,
                    'message': 'Localization failed',
                    'tracking_mode': 'lost'
                })
            
            navigation_state['frame_count'] = frame_idx + 1
            
            total_loop_time = time.time() - loop_start
            print(f"Frame {frame_idx}: Processed in {total_loop_time:.4f}s")
            
            time.sleep(0.01)
        
        total_time = time.time() - total_start_time
        avg_frame_time = sum(frame_times) / len(frame_times) if frame_times else 0
        
        sse_queue.put({
            'type': 'complete',
            'total_frames': navigation_state['frame_count'],
            'total_time': total_time,
            'avg_frame_time': avg_frame_time,
            'fps': len(frame_times) / total_time if total_time > 0 else 0
        })
        
    except Exception as e:
        sse_queue.put({
            'type': 'error',
            'message': f'Error: {str(e)}'
        })
    finally:
        if session_id is None or navigation_state.get('session_id') == session_id:
            navigation_state['active'] = False


def calculate_direction(from_x, from_y, to_x, to_y):
    import math
    dx = to_x - from_x
    dy = to_y - from_y
    # Legacy-compatible bearing convention (0=East, 90=South)
    angle = math.degrees(math.atan2(dy, dx))
    print(f"DEBUG: Calc Direction: ({from_x:.0f},{from_y:.0f})->({to_x:.0f},{to_y:.0f}) dx={dx:.1f} dy={dy:.1f} ang={angle:.1f}")
    return angle


# ==================== API Routes ====================

@app.route('/')
def index():
    return send_file('static/index_tailwind.html')


@app.route('/live-camera')
def live_camera():
    return send_file('static/live_camera.html')


@app.route('/api/live-localize', methods=['POST'])
def api_live_localize():
    frame_file = request.files.get('frame')
    if frame_file is None:
        return jsonify({'success': False, 'error': 'Missing frame file'}), 400

    frame_bytes = frame_file.read()
    if not frame_bytes:
        return jsonify({'success': False, 'error': 'Empty frame payload'}), 400

    np_buffer = np.frombuffer(frame_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({'success': False, 'error': 'Failed to decode frame'}), 400

    requested_floor = (request.form.get('floor_id') or '').strip() or None
    destination = (request.form.get('destination') or '').strip() or None
    destination_floor = (request.form.get('destination_floor') or '').strip() or None

    try:
        if requested_floor:
            selected_floor = set_active_floor(requested_floor)
        else:
            inferred_floor = infer_start_floor_from_frame(frame)
            selected_floor = set_active_floor(inferred_floor)
    except Exception as exc:
        return jsonify({'success': False, 'error': f'Failed to set active floor: {exc}'}), 500

    localizer_ref = localizer
    if localizer_ref is None:
        return jsonify({'success': False, 'error': 'Localizer is not initialized'}), 500
    localizer_ref.debug_mode = False

    localize_start = time.time()
    result, xy = localizer_ref.localize(frame)
    localize_time = time.time() - localize_start

    if not result.get('success') or xy is None:
        return jsonify({
            'success': False,
            'floor_id': selected_floor,
            'localize_time': localize_time,
            'method': result.get('method', 'unknown'),
            'num_inliers': int(result.get('num_inliers', 0) or 0),
            'num_matches': int(result.get('num_matches', 0) or 0),
            'inlier_ratio': float(result.get('inlier_ratio', 0.0) or 0.0),
            'median_reproj_error': result.get('median_reproj_error'),
            'message': 'Localization failed'
        })

    x, y = float(xy[0]), float(xy[1])
    raw_orientation = result['pose'].get('theta', 0) if result.get('pose') else 0
    orientation = normalize_heading_deg(90 - float(raw_orientation))

    route_info = None
    path_coords = []
    path_segments = []
    destination_coords = None
    direction_angle = orientation

    if destination:
        route_info = compute_navigation_route(
            selected_floor,
            x,
            y,
            destination,
            destination_floor
        )
        if route_info:
            path_coords = route_info.get('path_coords') or []
            path_segments = route_info.get('segments') or []

            destination_node_id = route_info.get('destination_node')
            if destination_node_id:
                if building_nodes and destination_node_id in building_nodes:
                    destination_data = building_nodes[destination_node_id]
                elif nodes and destination_node_id in nodes:
                    destination_data = nodes[destination_node_id]
                else:
                    destination_data = None

                if destination_data is not None:
                    destination_floor_id = destination_data.get('floor_id', destination_data.get('floor'))
                    if destination_floor_id == selected_floor:
                        destination_coords = {
                            'x': float(destination_data['x']),
                            'y': float(destination_data['y'])
                        }

            if len(path_coords) > 0:
                target_x, target_y = path_coords[0]
                for point in path_coords:
                    if len(point) < 2:
                        continue
                    candidate_x, candidate_y = float(point[0]), float(point[1])
                    if math.hypot(candidate_x - x, candidate_y - y) > 1.0:
                        target_x, target_y = candidate_x, candidate_y
                        break
                direction_angle = calculate_direction(x, y, target_x, target_y)

    relative_bearing = (direction_angle - orientation + 180) % 360 - 180
    if relative_bearing > 20:
        nav_text = 'Turn Right'
    elif relative_bearing < -20:
        nav_text = 'Turn Left'
    else:
        nav_text = 'Straight'

    return jsonify({
        'success': True,
        'floor_id': selected_floor,
        'position': {'x': x, 'y': y},
        'orientation': float(orientation),
        'direction': float(direction_angle),
        'relative_bearing': float(relative_bearing),
        'nav_text': nav_text,
        'path': path_coords,
        'path_segments': path_segments,
        'destination_coords': destination_coords,
        'map_image_url': f"/api/map-image?floor_id={selected_floor}",
        'localize_time': localize_time,
        'method': result.get('method', 'unknown'),
        'num_inliers': int(result.get('num_inliers', 0) or 0),
        'num_matches': int(result.get('num_matches', 0) or 0),
        'inlier_ratio': float(result.get('inlier_ratio', 0.0) or 0.0),
        'median_reproj_error': result.get('median_reproj_error')
    })


@app.route('/api/floors', methods=['GET'])
def get_floors():
    return jsonify({
        'floors': get_floor_list(),
        'default_floor': default_floor_id
    })


@app.route('/api/retrieval-mode', methods=['GET', 'POST'])
def get_or_set_retrieval_mode():
    global APP_RETRIEVAL_MODE

    if request.method == 'GET':
        return jsonify({
            'mode': APP_RETRIEVAL_MODE,
            'supported': sorted(SUPPORTED_RETRIEVAL_MODES)
        })

    data = request.json or {}
    requested_mode = data.get('mode')
    if requested_mode is None:
        return jsonify({'error': "Missing required field 'mode'"}), 400

    normalized = normalize_retrieval_mode(requested_mode)
    if str(requested_mode).strip().lower() not in SUPPORTED_RETRIEVAL_MODES:
        return jsonify({
            'error': f"Unsupported retrieval mode: {requested_mode}",
            'supported': sorted(SUPPORTED_RETRIEVAL_MODES)
        }), 400

    active_mode = switch_retrieval_mode(normalized)
    return jsonify({
        'success': True,
        'mode': active_mode,
        'supported': sorted(SUPPORTED_RETRIEVAL_MODES),
        'message': f"Retrieval mode switched to {active_mode}"
    })


@app.route('/api/rooms', methods=['GET'])
def get_rooms():
    if nodes is None and building_nodes is None:
        return jsonify({'rooms': [], 'error': 'System not initialized'})

    requested_floor = request.args.get('floor_id') or current_floor_id or default_floor_id
    include_all = request.args.get('all', '').lower() in {'1', 'true', 'yes'}

    if building_nodes and include_all:
        source_nodes = building_nodes
    elif building_nodes:
        source_nodes = nav.get_nodes_for_floor(building_nodes, requested_floor)
    else:
        source_nodes = nodes

    grouped_rooms = {}
    for node_id, data in source_nodes.items():
        floor_id = data.get('floor_id', data.get('floor', requested_floor))
        node_type = data.get('type', 'unknown')
        raw_name = data.get('name', '')
        display_name = normalize_place_name(raw_name)
        key = (str(floor_id), str(node_type), str(display_name))

        if key not in grouped_rooms:
            grouped_rooms[key] = {
                'id': node_id,
                'name': display_name,
                'type': node_type,
                'floor_id': floor_id,
                'x_sum': float(data['x']),
                'y_sum': float(data['y']),
                'count': 1
            }
        else:
            grouped_rooms[key]['x_sum'] += float(data['x'])
            grouped_rooms[key]['y_sum'] += float(data['y'])
            grouped_rooms[key]['count'] += 1

    rooms = []
    for info in grouped_rooms.values():
        count = max(1, int(info['count']))
        rooms.append({
            'id': info['id'],
            'name': info['name'],
            'type': info['type'],
            'floor_id': info['floor_id'],
            'x': info['x_sum'] / count,
            'y': info['y_sum'] / count
        })

    print(f"DEBUG: Returning {len(rooms)} rooms to frontend")
    return jsonify({'rooms': rooms})


@app.route('/api/map-image', methods=['GET'])
def get_map_image():
    floor_id = request.args.get('floor_id') or current_floor_id or default_floor_id
    map_image = get_floor_map_image(floor_id)
    if not map_image.exists():
        return jsonify({'error': 'Map image not found'}), 404
    return send_file(map_image, mimetype='image/jpeg')


@app.route('/api/upload-video', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file'}), 400
    
    file = request.files['video']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = UPLOAD_FOLDER / filename
        file.save(str(filepath))

        is_valid_video, video_error, metadata = validate_video_file(filepath)
        if not is_valid_video:
            try:
                filepath.unlink()
            except OSError:
                pass
            return jsonify({'error': video_error}), 400
        
        return jsonify({
            'success': True,
            'filename': filename,
            'path': str(filepath),
            'video_info': metadata
        })
    
    return jsonify({'error': 'Invalid file type'}), 400


@app.route('/api/start-navigation', methods=['POST'])
def start_navigation():
    data = request.json or {}
    
    video_filename = data.get('video_filename')
    origin = data.get('origin')
    destination = data.get('destination')
    interval = data.get('interval', 2)
    debug_mode = data.get('debug_mode', False)
    requested_start_floor = data.get('start_floor') or data.get('floor_id')
    start_floor = requested_start_floor
    destination_floor = data.get('destination_floor') or requested_start_floor or current_floor_id or default_floor_id
    
    if not all([video_filename, destination]):
        return jsonify({'error': 'Missing required parameters'}), 400
    
    video_path = UPLOAD_FOLDER / video_filename
    
    if not video_path.exists():
        return jsonify({'error': 'Video file not found'}), 404

    is_valid_video, video_error, _ = validate_video_file(video_path)
    if not is_valid_video:
        return jsonify({'error': video_error}), 400

    if start_floor:
        start_floor = set_active_floor(start_floor)
        destination_floor = destination_floor or start_floor
        
    session_id = time.time()
    navigation_state['session_id'] = session_id
    navigation_state['current_floor'] = start_floor
    navigation_state['destination_floor'] = destination_floor
    
    # Clear the sse_queue to remove old events
    while not sse_queue.empty():
        try:
            sse_queue.get_nowait()
        except queue.Empty:
            break
            
    thread = threading.Thread(
        target=process_navigation,
        args=(video_path, origin, destination, interval, debug_mode, session_id, start_floor, destination_floor)
    )
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'success': True,
        'message': 'Navigation started',
        'start_floor': start_floor,
        'destination_floor': destination_floor,
        'retrieval_mode': APP_RETRIEVAL_MODE
    })


@app.route('/api/stop-navigation', methods=['POST'])
def stop_navigation():
    navigation_state['active'] = False
    navigation_state['session_id'] = None
    return jsonify({'success': True})


# [NEW] Debug API Endpoints

@app.route('/api/keyframe/<keyframe_id>')
def serve_keyframe(keyframe_id):
    """Serve keyframe image dynamically"""
    mode = (request.args.get('mode') or 'orb').lower()
    keyframes_dir = get_keyframes_dir(request.args.get('floor_id'), mode)
    try:
        kf_id = int(keyframe_id)
        # Try both 4-digit padded and unpadded
        paths_to_check = [
            keyframes_dir / f"{kf_id:04d}" / "image.png",
            keyframes_dir / f"{kf_id:04d}" / "image.jpg",
            keyframes_dir / str(kf_id) / "image.png",
            keyframes_dir / str(kf_id) / "image.jpg"
        ]
    except ValueError:
        paths_to_check = [
            keyframes_dir / str(keyframe_id) / "image.png",
            keyframes_dir / str(keyframe_id) / "image.jpg"
        ]
    
    keyframe_path = None
    for p in paths_to_check:
        if p.exists():
            keyframe_path = p
            break
            
    if not keyframe_path:
        return jsonify({'error': f'Keyframe {keyframe_id} not found'}), 404
    
    # Determine mimetype from extension
    mime = 'image/jpeg' if keyframe_path.suffix.lower() == '.jpg' else 'image/png'
    return send_file(keyframe_path, mimetype=mime)


@app.route('/api/debug/data', methods=['GET'])
def get_debug_data():
    if not navigation_state.get('debug_mode', False):
         return jsonify({'error': 'Debug mode not enabled'}), 400
    
    def make_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.float32) or isinstance(obj, np.float64):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        return obj

    try:
        return jsonify(navigation_state.get('debug_data', {}))
    except TypeError:
        import json
        data = navigation_state.get('debug_data', {})
        return Response(json.dumps(data, default=make_serializable), mimetype='application/json')


@app.route('/api/debug/history', methods=['GET'])
def get_debug_history():
    if not navigation_state.get('debug_mode', False):
        return jsonify({'error': 'Debug mode was not enabled'}), 400
    
    # Return full rich history instead of just coordinates
    history = navigation_state.get('history', [])
    return jsonify({'history': history})


@app.route('/api/map')
def serve_map_image():
    floor_id = request.args.get('floor_id') or current_floor_id or default_floor_id
    map_image = get_floor_map_image(floor_id)
    if not map_image.exists():
        return jsonify({'error': 'Map image not found'}), 404
    return send_file(map_image, mimetype='image/jpeg')


@app.route('/api/query-frame/<path:filename>')
def serve_query_frame(filename):
    frame_path = Path(TEMP_FRAMES_FOLDER) / filename
    
    if not frame_path.exists():
        return jsonify({'error': f'Frame {filename} not found'}), 404
    
    return send_file(frame_path, mimetype='image/jpeg')


@app.route('/api/debug/frames/<int:frame_id>', methods=['GET'])
def get_debug_frame_info(frame_id):
    if not navigation_state.get('debug_mode', False):
         return jsonify({'error': 'Debug mode not enabled'}), 400
         
    frames = navigation_state.get('debug_data', {}).get('frames', [])
    if frame_id < 0 or frame_id >= len(frames):
        return jsonify({'error': 'Frame not found'}), 404
        
    def make_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.float32) or isinstance(obj, np.float64):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        return obj

    try:
        return jsonify(frames[frame_id])
    except TypeError:
        return Response(json.dumps(frames[frame_id], default=make_serializable), mimetype='application/json')


@app.route('/api/debug/match-viz/<int:frame_id>/<int:keyframe_id>', methods=['GET'])
def get_match_visualization(frame_id, keyframe_id):
    """
    Generate HLOC visualization for a specific query frame and database keyframe.
    """
    # 1. Get Query Info
    frames = navigation_state.get('debug_data', {}).get('frames', [])
    if frame_id < 0 or frame_id >= len(frames):
         return jsonify({'error': 'Frame not found'}), 404
         
    frame_info = frames[frame_id]
    query_filename = frame_info.get('frame_filename') or frame_info.get('frame_path')
    
    # Try looking for file in temp frames
    query_path = Path(TEMP_FRAMES_FOLDER) / query_filename
    
    if not query_path.exists():
         if 'query_' not in query_filename:
             query_path = Path(TEMP_FRAMES_FOLDER) / f"query_{frame_id:04d}.jpg"
         
    if not query_path.exists():
        return jsonify({'error': f'Query image file {query_filename} missing'}), 404

    # 2. Keyframe Path3
    kf_path = None
    viz_mode = (request.args.get('mode') or 'orb').lower()
    keyframes_dir = get_keyframes_dir(request.args.get('floor_id'), viz_mode)
    # Flexible search for keyframe
    paths_to_check = [
        keyframes_dir / f"{keyframe_id:04d}" / "image.png",
        keyframes_dir / f"{keyframe_id:04d}" / "image.jpg",
        keyframes_dir / str(keyframe_id) / "image.png",
        keyframes_dir / str(keyframe_id) / "image.jpg"
    ]
    
    for p in paths_to_check:
        if p.exists():
            kf_path = p
            break
            
    if not kf_path:
         return jsonify({'error': f'Keyframe {keyframe_id} image not found'}), 404

    # 3. Visualization
    try:
        import cv2
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import localize_version2 as loc # Import logic
        from hloc.utils.viz import cm_RdGn
        
        # Read Images
        img0 = cv2.imread(str(query_path))
        img1 = cv2.imread(str(kf_path))
        
        if img0 is None or img1 is None:
            return jsonify({'error': 'Failed to read images'}), 500
            
        img0 = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        
        viz_floor = request.args.get('floor_id') or current_floor_id or default_floor_id
        if viz_mode == 'superpoint':
            viz_localizer = get_or_create_comparison_localizer(viz_floor)
        else:
            viz_localizer = get_or_create_localizer(viz_floor)

        query_target_size = loc.get_reference_image_size_from_intrinsics(viz_localizer.K)
        if query_target_size is not None:
            img0 = loc.resize_query_image(img0, query_target_size)

        # Get Keyframe Data from Database
        try:
             kf_ids = viz_localizer.database['keyframe_ids']
             if keyframe_id not in kf_ids:
                 print(f"Keyframe {keyframe_id} not in database IDs: {kf_ids[:5]}...")
                 # Try finding via string/int conversion if needed, but assuming ID matches
                 return jsonify({'error': f'Keyframe ID {keyframe_id} not in database'}), 404
             
             kf_idx = kf_ids.index(keyframe_id)
             kf_kpts = viz_localizer.database['keypoints'][kf_idx]
             kf_desc = viz_localizer.database['descriptors'][kf_idx]
             kf_mp_ids = viz_localizer.database['mappoint_ids'][kf_idx]
             
             if 'keypoint_scores' in viz_localizer.database and kf_idx < len(viz_localizer.database['keypoint_scores']):
                 kf_scores = viz_localizer.database['keypoint_scores'][kf_idx]
             else:
                 kf_scores = np.ones(len(kf_kpts), dtype=np.float32)

        except Exception as e:
             return jsonify({'error': f'Database lookup failed: {str(e)}'}), 500

        # Extract Query Features
        # Use simple gray conversion
        gray0 = cv2.cvtColor(img0, cv2.COLOR_RGB2GRAY)
        
        # Helper to extract (Handle HLOC vs ORB internally in extract_features)
        # We assume the selected localizer has these models loaded if they exist
        q_kpts, q_desc, q_scores, _ = loc.extract_features(gray0, viz_localizer.superpoint_extractor)
        
        if q_desc is None:
             return jsonify({'error': 'Feature extraction failed'}), 500

        # Match 2D-2D
        mkpts0 = []
        mkpts1 = []
        mappoints_3d = []
        
        use_superglue = (viz_localizer.superglue_matcher is not None and loc.USE_SUPERGLUE)
        
        if use_superglue:
            # Match using Matcher wrapper which returns indices
             match_indices, match_conf = viz_localizer.superglue_matcher.match(
                q_kpts, q_desc, q_scores,
                kf_kpts, kf_desc, kf_scores,
                image0_shape=gray0.shape,
                image1_shape=(img1.shape[0], img1.shape[1]) 
            )
             # Filter matches
             valid = match_conf > 0.0
             match_indices = match_indices[valid]
             
             # Collect correspondences
             for q_idx, k_idx in match_indices:
                 mp_id = int(kf_mp_ids[k_idx])
                 # Only keep matches that have a 3D point (for verification)
                 if mp_id > 0 and mp_id in viz_localizer.mappoint_dict:
                     mkpts0.append(q_kpts[q_idx])
                     mkpts1.append(kf_kpts[k_idx])
                     mappoints_3d.append(viz_localizer.mappoint_dict[mp_id])
        else:
            # Fallback ORB
             bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
             q_desc_u = q_desc.astype(np.uint8)
             kf_desc_u = kf_desc.astype(np.uint8)
             
             try:
                 matches = bf.knnMatch(q_desc_u, kf_desc_u, k=2)
                 good = []
                 for m, n in matches:
                     if m.distance < 0.85 * n.distance:
                         good.append(m)
                         
                 for m in good:
                     q_idx = m.queryIdx
                     k_idx = m.trainIdx
                     mp_id = int(kf_mp_ids[k_idx])
                     if mp_id > 0 and mp_id in viz_localizer.mappoint_dict:
                         mkpts0.append(q_kpts[q_idx])
                         mkpts1.append(kf_kpts[k_idx])
                         mappoints_3d.append(viz_localizer.mappoint_dict[mp_id])
             except Exception as e:
                 print(f"ORB Match Error: {e}")

        mkpts0 = np.array(mkpts0)
        mkpts1 = np.array(mkpts1)
        mappoints_3d = np.array(mappoints_3d)
        
        # PnP RANSAC
        inliers_indices = []
        if len(mappoints_3d) >= 4:
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                mappoints_3d, mkpts0, viz_localizer.K, np.zeros(4),
                reprojectionError=12.0, iterationsCount=1000, flags=cv2.SOLVEPNP_P3P
            )
            if success and inliers is not None:
                inliers_indices = inliers.flatten()
        
        # Create Color Array (Green=Inlier, Red=Outlier)
        # By default red
        colors = np.array([[1.0, 0.0, 0.0]] * len(mkpts0))
        # Set inliers to green
        if len(inliers_indices) > 0:
            colors[inliers_indices] = [0.0, 1.0, 0.0]  # Green

        # Use HLOC visualization
        # HLOC uses cm_RdGn for inlier coloring (Red=Outlier, Green=Inlier)
        # We need to map boolean inliers to 0.0 (Red) and 1.0 (Green)
        # But cm_RdGn takes val in [0, 1]. Inliers should be green (1.0).
        
        color = np.zeros(len(mkpts0)) # Default 0.0 (Red)
        if len(inliers_indices) > 0:
            color[inliers_indices] = 1.0 # Green
            
        # Import custom colormap if not already imported
        # from hloc.utils.viz import cm_RdGn
        
        plot_images([img0, img1], dpi=300)
        
        # HLOC uses 'a=0.1' for matches in visualize_loc_from_log
        # We need to list-ify the colors for hloc's plot_matches
        
        cols = cm_RdGn(color)
        
        if len(mkpts0) > 0:
            plot_matches(mkpts0, mkpts1, color=cols.tolist(), lw=1.5, a=0.1)
        
        # Add text labels (matching HLOC style)
        text = f"inliers: {len(inliers_indices)}/{len(mkpts0)}"
        add_text(0, text)
        
        # HLOC standard labels (Improved visibility)
        opts = dict(pos=(0.01, 0.01), fs=12, lcolor='k', lwidth=2, va="bottom")
        add_text(0, f"Query: {query_filename}", **opts)
        add_text(1, f"Train: {keyframe_id}", **opts)

        # Save to buffer
        import io
        from flask import make_response
        buf = io.BytesIO()
        plt.savefig(buf, format='jpeg', bbox_inches='tight', pad_inches=0)
        buf.seek(0)
        plt.close(plt.gcf())
        
        response = make_response(send_file(buf, mimetype='image/jpeg'))
        response.headers['X-Num-Inliers'] = str(len(inliers_indices))
        response.headers['X-Num-Matches'] = str(len(mkpts0))
        return response
        
    except Exception as e:
        print(f"Viz Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/uploads/<path:filename>')
def serve_video(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route('/api/export-trajectory', methods=['GET'])
def export_trajectory():
    if not navigation_state.get('history'):
        return jsonify({'error': 'No trajectory data available'}), 404
    
    return jsonify({
        'video': navigation_state.get('video_filename'),
        'destination': navigation_state.get('destination'),
        'current_floor': navigation_state.get('current_floor'),
        'destination_floor': navigation_state.get('destination_floor'),
        'path_segments': navigation_state.get('path_segments', []),
        'history': navigation_state['history']
    })


@app.route('/api/navigation-stream')
def navigation_stream():
    def event_stream():
        while True:
            try:
                update = sse_queue.get(timeout=1)
                yield f"data: {json.dumps(update)}\n\n"
            except queue.Empty:
                yield f": keepalive\n\n"
    
    return Response(event_stream(), mimetype='text/event-stream')


initialize_system()

@app.route('/api/debug/enable-test-mode')
def enable_test_mode():
    navigation_state['debug_mode'] = True
    frames = []
    for i in range(5):
        frames.append({
            'frame_idx': i,
            'frame_path': f'query_{0 + i:04d}.jpg', # Assuming query_0000..0004 exist? Wait, listing showed query_0004..
            # Adjust to use existing files: 4,5,6,7,8
        })
        # Use existing files
        real_idx = 4 + i
        frames[i]['frame_idx'] = i # Logical index in debug data
        frames[i]['frame_path'] = f'query_{real_idx:04d}.jpg'
        frames[i]['position'] = [100.0 + i, 100.0 + i]
        frames[i]['pose'] = {'theta': 0.0}
        frames[i]['num_matches'] = 10
        frames[i]['num_inliers'] = 5
        frames[i]['retrieved_keyframes'] = []

    # Frame 0 (which maps to query_0004.jpg) matched with keyframe 1
    frames[0]['retrieved_keyframes'] = [
        {'keyframe_id': 1, 'score': 0.5},
        {'keyframe_id': 2, 'score': 0.4}
    ]
    
    navigation_state['debug_data'] = {'frames': frames, 'comparison_modes': ['orb'], 'baseline_mode': 'orb'}
    return jsonify({'status': 'Test mode enabled', 'frame_count': len(frames)})


if __name__ == '__main__':
    try:
        binding = resolve_server_binding(SERVER_HOST, SERVER_PORT)
    except OSError as exc:
        print("\n" + "="*50)
        print("[ERROR] Indoor Navigation Web Server")
        print("="*50)
        print(f"[!] Requested bind: {SERVER_HOST}:{SERVER_PORT}")
        print(str(exc))
        print("="*50 + "\n")
        raise SystemExit(1)

    lan_ip = get_lan_ip()
    effective_host = binding['host']
    effective_port = binding['port']
    ssl_context = None
    https_warning = None
    if ENABLE_HTTPS:
        ssl_context, https_warning = prepare_dev_ssl_context(effective_host, lan_ip)
    effective_https = ssl_context is not None
    scheme = 'https' if effective_https else 'http'
    print("\n" + "="*50)
    print("[*] Indoor Navigation Web Server")
    print("="*50)
    print(f"[+] Local URL : {scheme}://localhost:{effective_port}")
    if effective_host == '0.0.0.0':
        print(f"[+] LAN URL   : {scheme}://{lan_ip}:{effective_port}")
    else:
        print(f"[!] LAN URL   : unavailable while bound to {effective_host}")
    print(f"[+] Bind Host : {effective_host}")
    if binding['fallback_reason']:
        print(f"[!] Binding   : {binding['fallback_reason']}")
    if effective_https:
        print(f"[+] HTTPS     : enabled ({Path(ssl_context[0]).name})")
    elif ENABLE_HTTPS:
        print("[!] HTTPS     : requested but unavailable")
        if https_warning:
            print(f"[!] Reason    : {https_warning}")
        print("[!] Falling back to HTTP.")
    else:
        print("[!] HTTPS     : disabled")
        print("[!] Mobile camera may be blocked on some browsers if not HTTPS.")
    print("="*50 + "\n")
    run_kwargs = {
        'debug': APP_DEBUG,
        'threaded': True,
        'host': effective_host,
        'port': effective_port
    }
    if effective_https:
        run_kwargs['ssl_context'] = ssl_context
    app.run(**run_kwargs)

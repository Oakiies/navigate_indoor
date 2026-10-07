"""Blueprint for live-localize and retrieval-mode endpoints."""
import math
import time

import cv2
import numpy as np
from flask import Blueprint, jsonify, request

import config
from services.state import state
from services.floor_service import set_active_floor
from services.floor_detection import infer_start_floor_from_frame
from services.localizer_service import switch_retrieval_mode
from services.nav_service import compute_navigation_route
from utils.heading import normalize_heading_deg, calculate_direction

localization_bp = Blueprint('localization', __name__)


@localization_bp.route('/api/live-localize', methods=['POST'])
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

    localizer_ref = state.localizer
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
        route_info = compute_navigation_route(selected_floor, x, y, destination, destination_floor)
        if route_info:
            path_coords = route_info.get('path_coords') or []
            path_segments = route_info.get('segments') or []

            destination_node_id = route_info.get('destination_node')
            if destination_node_id:
                if state.building_nodes and destination_node_id in state.building_nodes:
                    destination_data = state.building_nodes[destination_node_id]
                elif state.nodes and destination_node_id in state.nodes:
                    destination_data = state.nodes[destination_node_id]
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


@localization_bp.route('/api/retrieval-mode', methods=['GET', 'POST'])
def get_or_set_retrieval_mode():
    if request.method == 'GET':
        return jsonify({
            'mode': state.retrieval_mode,
            'supported': sorted(config.SUPPORTED_RETRIEVAL_MODES)
        })

    data = request.get_json(force=True, silent=True) or {}
    requested_mode = data.get('mode')
    if requested_mode is None:
        return jsonify({'error': "Missing required field 'mode'"}), 400

    if str(requested_mode).strip().lower() not in config.SUPPORTED_RETRIEVAL_MODES:
        return jsonify({
            'error': f"Unsupported retrieval mode: {requested_mode}",
            'supported': sorted(config.SUPPORTED_RETRIEVAL_MODES)
        }), 400

    active_mode = switch_retrieval_mode(requested_mode)
    return jsonify({
        'success': True,
        'mode': active_mode,
        'supported': sorted(config.SUPPORTED_RETRIEVAL_MODES),
        'message': f"Retrieval mode switched to {active_mode}"
    })

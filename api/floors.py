"""Blueprint for floor, room, and map-image endpoints."""
from flask import Blueprint, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

import config
from services.state import state
from services.floor_service import get_floor_map_image, get_floor_list
from services.nav_service import normalize_place_name
from services.video_processor import allowed_file, validate_video_file, _needs_transcode, transcode_to_h264
import core.navigation as nav

floors_bp = Blueprint('floors', __name__)


@floors_bp.route('/api/floors', methods=['GET'])
def get_floors():
    return jsonify({
        'floors': get_floor_list(),
        'default_floor': state.default_floor_id
    })


@floors_bp.route('/api/rooms', methods=['GET'])
def get_rooms():
    if state.nodes is None and state.building_nodes is None:
        return jsonify({'rooms': [], 'error': 'System not initialized'})

    requested_floor = request.args.get('floor_id') or state.current_floor_id or state.default_floor_id
    include_all = request.args.get('all', '').lower() in {'1', 'true', 'yes'}

    if state.building_nodes and include_all:
        source_nodes = state.building_nodes
    elif state.building_nodes:
        source_nodes = nav.get_nodes_for_floor(state.building_nodes, requested_floor)
    else:
        source_nodes = state.nodes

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


@floors_bp.route('/api/map-image', methods=['GET'])
def get_map_image():
    floor_id = request.args.get('floor_id') or state.current_floor_id or state.default_floor_id
    map_image = get_floor_map_image(floor_id)
    if not map_image.exists():
        return jsonify({'error': 'Map image not found'}), 404
    return send_file(map_image, mimetype='image/jpeg')


@floors_bp.route('/api/upload-video', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file'}), 400

    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = config.UPLOAD_FOLDER / filename
        file.save(str(filepath))

        if _needs_transcode(filepath):
            try:
                filepath = transcode_to_h264(filepath)
                filename = filepath.name
            except Exception as exc:
                print(f"[WARN] Transcode to H.264 failed, keeping original file ({exc})")

        is_valid_video, video_error, metadata = validate_video_file(filepath)
        if not is_valid_video:
            try:
                filepath.unlink()
            except OSError:
                pass
            return jsonify({'error': video_error}), 400

        return jsonify({'success': True, 'filename': filename, 'path': str(filepath), 'video_info': metadata})

    return jsonify({'error': 'Invalid file type'}), 400


@floors_bp.route('/uploads/<path:filename>')
def serve_video(filename):
    return send_from_directory(config.UPLOAD_FOLDER, filename)


@floors_bp.route('/api/demo-video')
def serve_demo_video():
    """Serve the pre-rendered AR video used by the local demo mode."""
    if not config.DEMO_VIDEO_PATH.exists():
        return jsonify({'error': 'Pre-rendered AR demo video not found'}), 404
    return send_file(
        config.DEMO_VIDEO_PATH,
        mimetype='video/mp4',
        conditional=True,
        etag=True,
        max_age=0,
    )

"""Blueprint for navigation session endpoints and SSE stream."""
import json
import queue
import threading
import time

from flask import Blueprint, jsonify, request, Response

import config
from services.state import state
from services.session import NavigationSession
from services.floor_service import set_active_floor
from services.video_processor import validate_video_file, process_navigation

navigation_bp = Blueprint('navigation', __name__)


@navigation_bp.route('/api/start-navigation', methods=['POST'])
def start_navigation():
    data = request.get_json(force=True, silent=True) or {}

    video_filename = data.get('video_filename')
    destination = data.get('destination')
    interval = float(data.get('interval') or 1.5)
    debug_mode = bool(data.get('debug_mode', False))
    requested_start_floor = data.get('start_floor') or data.get('floor_id')
    start_floor = requested_start_floor or None
    destination_floor = (
        data.get('destination_floor')
        or requested_start_floor
        or state.current_floor_id
        or state.default_floor_id
    )

    if not video_filename or not destination:
        return jsonify({'error': 'Missing required parameters'}), 400

    # The built-in demo is stored outside uploads so it is never overwritten
    # by a user upload. All other values continue to resolve inside uploads.
    if str(video_filename) == config.DEMO_VIDEO_FILENAME:
        video_path = config.DEMO_VIDEO_PATH
    else:
        video_path = config.UPLOAD_FOLDER / str(video_filename)
    if not video_path.exists():
        return jsonify({'error': 'Video file not found'}), 404

    is_valid_video, video_error, _ = validate_video_file(video_path)
    if not is_valid_video:
        return jsonify({'error': video_error}), 400

    if start_floor:
        start_floor = set_active_floor(start_floor)
        destination_floor = destination_floor or start_floor

    session_id = str(time.time())

    # Deactivate any previously running session before starting a new one
    prev_session = state.get_latest_session()
    if prev_session and prev_session.active:
        prev_session.active = False

    session = NavigationSession(
        session_id=session_id,
        destination=destination,
        destination_floor=destination_floor,
        video_filename=str(video_filename),
        retrieval_mode=state.retrieval_mode,
        debug_mode=debug_mode,
        start_floor=start_floor
    )
    state.sessions[session_id] = session

    thread = threading.Thread(
        target=process_navigation,
        args=(session, video_path, interval)
    )
    thread.daemon = True
    thread.start()

    return jsonify({
        'success': True,
        'message': 'Navigation started',
        'session_id': session_id,
        'start_floor': start_floor,
        'destination_floor': destination_floor,
        'retrieval_mode': state.retrieval_mode
    })


@navigation_bp.route('/api/stop-navigation', methods=['POST'])
def stop_navigation():
    data = request.get_json(force=True, silent=True) or {}
    session_id = data.get('session_id')
    session = state.sessions.get(session_id) if session_id else state.get_latest_session()
    if session:
        session.active = False
        state.sessions.pop(session.session_id, None)
    return jsonify({'success': True})


@navigation_bp.route('/api/navigation-stream')
def navigation_stream():
    session_id = request.args.get('session_id')
    session = state.sessions.get(session_id) if session_id else state.get_latest_session()

    if session is None:
        return jsonify({'error': 'No active navigation session'}), 404

    q = session.queue
    sid = session.session_id

    def event_stream():
        try:
            while True:
                try:
                    update = q.get(timeout=1)
                    yield f"data: {json.dumps(update)}\n\n"
                    utype = update.get('type')
                    if utype == 'complete':
                        break
                    # Per-frame localization misses carry a 'frame' key and are
                    # transient (video often starts on a bad frame). They must NOT
                    # close the stream. Only fatal errors (no 'frame') terminate.
                    if utype == 'error' and 'frame' not in update:
                        break
                except queue.Empty:
                    yield ": keepalive\n\n"
        finally:
            state.sessions.pop(sid, None)

    return Response(event_stream(), mimetype='text/event-stream')


@navigation_bp.route('/api/export-trajectory', methods=['GET'])
def export_trajectory():
    session_id = request.args.get('session_id')
    session = state.sessions.get(session_id) if session_id else state.get_latest_session()

    if session is None or not session.history:
        return jsonify({'error': 'No trajectory data available'}), 404

    return jsonify({
        'video': session.video_filename,
        'destination': session.destination,
        'current_floor': session.current_floor,
        'destination_floor': session.destination_floor,
        'path_segments': session.path_segments,
        'history': session.history
    })

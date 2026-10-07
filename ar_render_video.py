"""Render a CONTINUOUS AR overlay video (not isolated frames) — one Kalman
smoother running the whole segment, exactly like the live app would behave
as the user actually walks, so the chevron trail's updates and turn timing
can be checked for consistency frame-to-frame instead of judged from
disconnected snapshots.

Run from navigate_indoor/:  .venv/Scripts/python.exe ar_render_video.py
"""
import math
import numpy as np
import cv2

from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.nav_service import compute_navigation_route
from core.smoothing import create_smoother
from core import navigation as nav
import localization_config as lc
from services.video_processor import _sticky_turn, _sticky_route, _ar_world
from ar_render_chevrons import render_payload
from ar_render_realcheck import draw_turn_card, draw_straight_cue, TURN_FAR

VIDEO = 'uploads/floor5_2.mp4'
DEST = '510'
FLOOR = 'floor5'
FPS = 60.0
START_FRAME = 2650
END_FRAME = 4250
STEP = 3                 # process every 3rd real frame (~20 fps of AR updates)
OUT_PATH = '_ar_chevrons/walk_continuous.avi'  # MJPG/AVI — mp4v/H264 writers on this
                                                 # OpenCV build produce files Windows'
                                                 # built-in player rejects ("element not
                                                 # found"); MJPG/AVI is universally playable.
OUT_FPS = 20


class _Session:
    """_sticky_turn (services/video_processor.py) needs a session-like object
    with a mutable .active_turn attribute — it locks the turn card to the
    corner the user is currently executing instead of re-evaluating
    next_turn_info() fresh every frame, which otherwise jumps to the NEXT
    corner (and shows "go straight") a few px before the user has actually
    finished the current turn."""
    active_turn = None
    route_cache = None


def main():
    print('init...', flush=True)
    initialize_system(); set_active_floor(FLOOR)
    loc = state.localizer
    # The app's configured smoother, not a hand-picked one. It runs the EKF,
    # which needs a heading every frame; feeding it a Kalman config and
    # measured_heading=None produced a different track from production, so the
    # frames rendered here were never the frames the app would show.
    smoother = create_smoother(lc.SMOOTHER_CONFIG['position'])
    session = _Session()
    cap = cv2.VideoCapture(VIDEO)

    writer = None
    n_written = 0
    fi = START_FRAME
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    while fi <= END_FRAME:
        ok, frame = cap.read()
        if not ok:
            break
        ts = fi / FPS
        result, xy = loc.localize(frame)
        x = y = None
        if result.get('success') and xy is not None:
            sm = smoother.update(float(xy[0]), float(xy[1]), ts,
                                 int(result.get('num_inliers', 0) or 0),
                                 measured_heading=result.get('heading'))
            if len(sm) >= 2 and sm[0] is not None:
                x, y = sm[0], sm[1]

        if x is not None:
            route = _sticky_route(session, FLOOR, x, y, DEST, FLOOR)
            pc = route['path_coords'] if route else []
            nt = _sticky_turn(session, x, y, nav.next_turn_info(x, y, pc)) if pc else None
            # Exactly the payload the browser gets, so what is checked here is
            # what actually ships.
            payload = _ar_world(
                loc, FLOOR, result.get('pose'), x, y, pc,
                int(result.get('num_inliers', 0) or 0),
                image_size=(frame.shape[1], frame.shape[0]),
                reproj_error=result.get('median_reproj_error'),
            )
            vis = render_payload(frame, payload)
            if nt and nt['dist'] < TURN_FAR:
                draw_turn_card(vis, nt['dir'], nt['dist'])
            else:
                draw_straight_cue(vis)
            cv2.putText(vis, f'f{fi}  t={ts:.1f}s  pos=({x:.0f},{y:.0f})', (20, vis.shape[0] - 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        else:
            vis = frame.copy()
            cv2.putText(vis, f'f{fi}  t={ts:.1f}s  NO FIX', (20, vis.shape[0] - 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

        if writer is None:
            h, w = vis.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            writer = cv2.VideoWriter(OUT_PATH, fourcc, OUT_FPS, (w, h))
        writer.write(vis)
        n_written += 1
        if n_written % 20 == 0:
            print(f'  f{fi}  ({n_written} frames written)', flush=True)

        fi += STEP
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)

    if writer is not None:
        writer.release()
    cap.release()
    print(f'DONE — wrote {n_written} frames to {OUT_PATH} ({n_written/OUT_FPS:.1f}s @ {OUT_FPS}fps)')


if __name__ == '__main__':
    main()

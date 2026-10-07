"""End-to-end check of the ar_world payload the browser will receive.

Verifies the real pipeline (localize -> route -> ar_service) produces a payload
that is well-formed, and independently reproduces the three.js camera maths in
numpy so the browser's projection can be compared against OpenCV's. If those
two disagree, the overlay would be misplaced in the browser even though every
offline render looked right.
"""
import json
import math

import numpy as np
import cv2

from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.video_processor import _sticky_route, _ar_world
from core.smoothing import create_smoother

VIDEO = 'uploads/floor5_2.mp4'
DEST = '510'
FLOOR = 'floor5'
FPS = 60.0
TARGET = 2700
NEAR, FAR = 0.02, 500.0


class _Session:
    active_turn = None
    route_cache = None


def gl_project(payload, pt_world, canvas_w, canvas_h):
    """Reproduce ar_world.js: intrinsics -> GL projection, pose -> view."""
    fx, fy, cx, cy = payload['K']
    w, h = payload['imgWH']
    P = np.array([
        [2 * fx / w, 0, 1 - 2 * cx / w, 0],
        [0, 2 * fy / h, 2 * cy / h - 1, 0],
        [0, 0, -(FAR + NEAR) / (FAR - NEAR), -2 * FAR * NEAR / (FAR - NEAR)],
        [0, 0, -1, 0],
    ], float)

    R = np.asarray(payload['R'], float)
    t = np.asarray(payload['t'], float)
    Rt = R.T
    c = -Rt @ t
    flip = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    M = np.eye(4)
    M[:3, :3] = Rt @ flip          # camera-to-world basis, y/z flipped for GL
    M[:3, 3] = c
    view = np.linalg.inv(M)

    clip = P @ view @ np.array([*pt_world, 1.0])
    ndc = clip[:3] / clip[3]
    return ((ndc[0] + 1) / 2 * canvas_w, (1 - ndc[1]) / 2 * canvas_h)


def main():
    print('init...', flush=True)
    initialize_system(); set_active_floor(FLOOR)
    loc = state.localizer
    cap = cv2.VideoCapture(VIDEO)
    smoother = create_smoother({'type': 'kalman'})
    session = _Session()

    fi = TARGET - 200
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    x = y = None
    result = frame = None
    while fi <= TARGET:
        ok, frame = cap.read()
        if not ok:
            break
        result, xy = loc.localize(frame)
        if result.get('success') and xy is not None:
            sm = smoother.update(float(xy[0]), float(xy[1]), fi / FPS,
                                 int(result.get('num_inliers', 0) or 0), measured_heading=None)
            if len(sm) >= 2 and sm[0] is not None:
                x, y = sm[0], sm[1]
        fi += 3
    cap.release()
    assert x is not None, 'no fix'

    route = _sticky_route(session, FLOOR, x, y, DEST, FLOOR)
    pc = route['path_coords']
    h, w = frame.shape[:2]
    payload = _ar_world(loc, FLOOR, result.get('pose'), x, y, pc,
                        result.get('num_inliers', 0), image_size=(w, h))

    print('\n== payload ==')
    if payload is None:
        print('NONE - frontend would fall back to the 2D cue'); return

    # Dumped so the browser test can render the REAL payload rather than a
    # hand-written stand-in that might quietly differ from what ships.
    with open('_ar_payload.json', 'w', encoding='utf-8') as fh:
        json.dump(payload, fh)
    print(f'  K      = {[round(v,1) for v in payload["K"]]}')
    print(f'  imgWH  = {payload["imgWH"]}')
    print(f'  t      = {[round(v,3) for v in payload["t"]]}')
    print(f'  chevrons = {len(payload["chevrons"])} x {len(payload["chevrons"][0])} pts')
    print(f'  JSON size = {len(json.dumps(payload))} bytes')

    # Every value must survive JSON without NaN/Inf, or the browser silently dies.
    blob = json.dumps(payload)
    assert 'NaN' not in blob and 'Infinity' not in blob, 'non-finite value in payload!'
    print('  finite: OK')

    print('\n== browser projection vs OpenCV (px on the video frame) ==')
    K = np.asarray(loc.K, float)
    R = np.asarray(result['pose']['R'], float)
    t = np.asarray(result['pose']['t'], float).reshape(3)
    rvec, _ = cv2.Rodrigues(R)
    worst = 0.0
    for ci, poly in enumerate(payload['chevrons']):
        for pi, p in enumerate(poly):
            pw = np.asarray(p, float)
            cvp = cv2.projectPoints(pw.reshape(1, 3), rvec, t, K, np.zeros(4))[0].reshape(-1)
            glp = gl_project(payload, pw, w, h)
            d = math.hypot(cvp[0] - glp[0], cvp[1] - glp[1])
            worst = max(worst, d)
            if pi == 0:
                print(f'  chevron{ci}: opencv=({cvp[0]:7.1f},{cvp[1]:7.1f})  '
                      f'three.js=({glp[0]:7.1f},{glp[1]:7.1f})  diff={d:.3f}px')
    print(f'\n  worst disagreement over all {sum(len(p) for p in payload["chevrons"])} '
          f'vertices: {worst:.4f} px')
    print('  ' + ('MATCH - browser will draw where OpenCV says' if worst < 0.5
                  else 'MISMATCH - three.js camera setup is wrong'))


if __name__ == '__main__':
    main()

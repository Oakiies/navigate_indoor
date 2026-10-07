"""Look at the arrows around t=15 s with the readability filter switched OFF.

The filter now blanks these frames, but blanking is only the right answer if
the arrows were unreadable because of viewing angle. If they were tilted
because the geometry itself is wrong, hiding them would be covering up a bug -
so this renders them anyway and measures where each one sits and how it is
oriented relative to the route.
"""
import math
import os

import numpy as np
import cv2

import services.ar_service as ar
# Disable the legibility filter for this probe only.
ar.MIN_ARROW_SPAN_FRAC = 0.0
ar.MIN_ARROW_ASPECT = 0.0

from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.video_processor import _sticky_route, _sticky_turn
from ar_render_chevrons import render_payload
from core.smoothing import create_smoother
from core import navigation as nav
from core.ar_geometry import FloorProjector, M_PER_PX
import localization_config as lc

VIDEO = 'D:/video/floor5_2.mp4'
DEST = '510'
FLOOR = 'floor5'
FPS = 59.94
START_S, END_S, INTERVAL_S = 4.0, 22.0, 1.5
OUT = '_ar_t15_raw'


class _Session:
    active_turn = None
    route_cache = None
    ar_hold = None
    ar_last_ts = None
    ar_step_s = None


def main():
    os.makedirs(OUT, exist_ok=True)
    print('init...', flush=True)
    initialize_system(); set_active_floor(FLOOR)
    loc = state.localizer
    proj = FloorProjector(loc.H_matrix, loc.floor_config)
    K = np.asarray(loc.K, float)
    smoother = create_smoother(lc.SMOOTHER_CONFIG['position'])
    session = _Session()
    cap = cv2.VideoCapture(VIDEO)
    step = int(round(INTERVAL_S * FPS))

    print(f'{"t(s)":>6} {"n":>3} {"span_px":>8} {"aspect":>7} {"screen_x":>9} '
          f'{"tilt_vs_route":>14} {"roll":>6}  reason')
    fi = int(START_S * FPS)
    while fi <= int(END_S * FPS):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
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
        if x is None:
            print(f'{ts:>6.1f} {"":>3} {"":>8} {"":>7} {"":>9} {"":>14} {"":>6}  no fix')
            fi += step
            continue

        route = _sticky_route(session, FLOOR, x, y, DEST, FLOOR)
        pc = route['path_coords'] if route else []
        payload, why = ar.build_ar_world_debug(
            loc, FLOOR, result.get('pose'), x, y, pc,
            int(result.get('num_inliers', 0) or 0),
            image_size=(frame.shape[1], frame.shape[0]),
            reproj_error=result.get('median_reproj_error'))
        nt = _sticky_turn(session, x, y, nav.next_turn_info(x, y, pc)) if pc else None

        if not payload:
            print(f'{ts:>6.1f} {"":>3} {"":>8} {"":>7} {"":>9} {"":>14} {"":>6}  {why}')
            fi += step
            continue

        R = np.asarray(payload['R'], float)
        t = np.asarray(payload['t'], float).reshape(3)
        rvec, _ = cv2.Rodrigues(R)
        uv = cv2.projectPoints(np.asarray(payload['chevrons'][0], float),
                               rvec, t, K, np.zeros(4))[0].reshape(-1, 2)
        w = uv[:, 0].max() - uv[:, 0].min()
        h = uv[:, 1].max() - uv[:, 1].min()
        span, aspect = max(w, h), (min(w, h) / max(w, h) if max(w, h) > 0 else 0)
        tail, tip = uv[[0, 1]].mean(axis=0), uv[4]
        a_ang = math.degrees(math.atan2(tip[1] - tail[1], tip[0] - tail[0]))

        # Route direction on screen, from the world (not from other arrows), so
        # a systematic orientation error cannot hide by moving everything.
        best_i, feet = nav._nearest_on_path(x, y, pc)
        ahead = nav._forward_point(pc, best_i, feet, 25.0)
        dx, dy = ahead[0] - feet[0], ahead[1] - feet[1]
        L = math.hypot(dx, dy) or 1.0
        p0 = proj.floor_point(feet[0], feet[1])
        p1 = proj.floor_point(feet[0] + dx / L * 12.0, feet[1] + dy / L * 12.0)
        pp = cv2.projectPoints(np.array([p0, p1]), rvec, t, K, np.zeros(4))[0].reshape(-1, 2)
        r_ang = math.degrees(math.atan2(pp[1][1] - pp[0][1], pp[1][0] - pp[0][0]))
        tilt = ((a_ang - r_ang + 180) % 360) - 180

        up_w = -proj.down
        cam_right = R.T @ np.array([1.0, 0.0, 0.0])
        roll = 90.0 - math.degrees(math.acos(abs(float(np.clip(
            np.dot(cam_right / np.linalg.norm(cam_right), up_w), -1, 1)))))

        print(f'{ts:>6.1f} {len(payload["chevrons"]):>3} {span:>8.0f} {aspect:>7.2f} '
              f'{uv[:,0].mean():>9.0f} {tilt:>+14.1f} {roll:>+6.1f}  {why}')

        vis = render_payload(frame, payload)
        cv2.putText(vis, f't={ts:.1f}s span={span:.0f}px aspect={aspect:.2f} tilt={tilt:+.1f}',
                    (20, vis.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 0), 2, cv2.LINE_AA)
        cv2.imwrite(f'{OUT}/t{ts:05.1f}.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
        fi += step
    cap.release()
    print(f'\nframes written to {OUT}/')


if __name__ == '__main__':
    main()

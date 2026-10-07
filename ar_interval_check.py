"""Sample the video at the app's real cadence and judge the AR on those frames.

The live pipeline processes one frame every `interval` seconds (1.5 s by
default), so these are the frames a user actually sees the overlay drawn on -
inspecting anything denser flatters it.

Also measures the arrow's TILT: the angle between the arrow's own axis in the
image and the direction the corridor recedes. Some tilt is honest (the floor is
seen in perspective, and the phone itself may be rolled), so the two are
reported separately:

  path_tilt   arrow axis vs the route's direction on screen - should be ~0;
              anything large means the arrow is not aligned with the walkway.
  roll        how far the phone is rolled from level - tilts everything drawn,
              including the arrow, and is genuinely present in the footage.
"""
import math
import os

import numpy as np
import cv2

from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.video_processor import _sticky_route, _sticky_turn, _ar_world, _ar_world_or_hold
from services.ar_service import build_ar_world_debug
from ar_render_chevrons import render_payload
from ar_render_realcheck import draw_turn_card, draw_straight_cue, TURN_FAR
from core.smoothing import create_smoother
from core import navigation as nav
from core.ar_geometry import FloorProjector, M_PER_PX
import localization_config as lc

VIDEO = 'D:/video/floor5_2.mp4'
DEST = '510'
FLOOR = 'floor5'
FPS = 59.94
INTERVAL_S = 1.5                       # the app's default cadence
START_S, END_S = 20.0, 36.0
OUT = '_ar_cont'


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
    print(f'sampling every {step} frames ({INTERVAL_S}s)\n')
    print(f'{"t(s)":>6} {"frame":>6} {"n_arrow":>8} {"path_tilt":>10} {"roll":>7}  state')

    tilts, rolls = [], []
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

        payload = None
        why = 'no_fix'
        if x is not None:
            route = _sticky_route(session, FLOOR, x, y, DEST, FLOOR)
            pc = route['path_coords'] if route else []
            fresh, why = build_ar_world_debug(
                loc, FLOOR, result.get('pose'), x, y, pc,
                int(result.get('num_inliers', 0) or 0),
                image_size=(frame.shape[1], frame.shape[0]),
                reproj_error=result.get('median_reproj_error'))
            payload = _ar_world_or_hold(session, ts, fresh)
            nt = _sticky_turn(session, x, y, nav.next_turn_info(x, y, pc)) if pc else None
        else:
            payload = _ar_world_or_hold(session, ts, None)
            nt = None

        tilt_s = roll_s = ''
        if payload and result.get('pose'):
            R = np.asarray(payload['R'], float)
            t = np.asarray(payload['t'], float).reshape(3)
            rvec, _ = cv2.Rodrigues(R)
            poly = np.asarray(payload['chevrons'][0], float)
            uv = cv2.projectPoints(poly, rvec, t, K, np.zeros(4))[0].reshape(-1, 2)
            # arrow axis on screen: tail midpoint -> tip (index 4 of the outline)
            tail = uv[[0, 1]].mean(axis=0)
            tip = uv[4]
            a_ang = math.degrees(math.atan2(tip[1] - tail[1], tip[0] - tail[0]))
            # the route's own direction on screen at that spot
            far = np.asarray(payload['chevrons'][min(1, len(payload['chevrons']) - 1)], float)
            fv = cv2.projectPoints(far, rvec, t, K, np.zeros(4))[0].reshape(-1, 2).mean(axis=0)
            cen = uv.mean(axis=0)
            p_ang = math.degrees(math.atan2(fv[1] - cen[1], fv[0] - cen[0]))
            d = ((a_ang - p_ang + 180) % 360) - 180
            # phone roll: the camera's x axis vs the floor plane's horizontal
            up_w = -proj.down
            cam_right = R.T @ np.array([1.0, 0.0, 0.0])
            roll = 90.0 - math.degrees(math.acos(
                abs(float(np.clip(np.dot(cam_right / np.linalg.norm(cam_right), up_w), -1, 1)))))
            if len(payload['chevrons']) > 1:
                tilts.append(abs(d))
                tilt_s = f'{d:+.1f}'
            rolls.append(roll)
            roll_s = f'{roll:+.1f}'

        n_arrow = len(payload['chevrons']) if payload else 0
        tag = why if payload else f'{why} (blank)'
        if payload and payload.get('heldAge') is not None:
            tag += ' [held]'
        print(f'{ts:>6.1f} {fi:>6} {n_arrow:>8} {tilt_s:>10} {roll_s:>7}  {tag}')

        vis = render_payload(frame, payload) if payload else frame.copy()
        if nt and nt['dist'] < TURN_FAR:
            draw_turn_card(vis, nt['dir'], nt['dist'])
        else:
            draw_straight_cue(vis)
        cv2.putText(vis, f't={ts:.1f}s  f{fi}  arrows={n_arrow}', (20, vis.shape[0] - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.imwrite(f'{OUT}/t{ts:05.1f}.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
        fi += step
    cap.release()

    if tilts:
        a = np.array(tilts)
        print(f'\narrow vs route direction: mean {a.mean():.1f} deg, max {a.max():.1f} deg')
        print('  ' + ('aligned with the walkway' if a.mean() < 12 else
                      'MISALIGNED - the arrow is not following the route'))
    if rolls:
        r = np.array(rolls)
        print(f'phone roll: mean {r.mean():+.1f} deg, range {r.min():+.1f}..{r.max():+.1f}')
    print(f'\nframes written to {OUT}/')


if __name__ == '__main__':
    main()

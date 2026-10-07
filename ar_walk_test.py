"""Scratch experiment: run the floor5_2 video through localization + routing to
510 and log the AR turn decisions (next_turn / bend) per sampled frame, to check
whether turns fire correctly and match the map. Run from navigate_indoor/."""
import sys, time, cv2, math
import numpy as np

from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.nav_service import compute_navigation_route
from core.smoothing import create_smoother
from core import navigation as nav

VIDEO = 'uploads/floor5_2.mp4'
DEST = '510'
FLOOR = 'floor5'
STEP_FRAMES = 60          # ~1s at 60fps
OUT = open('ar_test.log', 'w', encoding='utf-8')


def log(s):
    print(s, flush=True)
    OUT.write(s + '\n'); OUT.flush()


def main():
    log('init...')
    initialize_system()
    set_active_floor(FLOOR)
    loc = state.localizer
    smoother = create_smoother({'type': 'kalman'})

    cap = cv2.VideoCapture(VIDEO)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    log(f'frames={n} fps={fps:.1f} dest={DEST}')

    fi = 0
    while fi < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            break
        ts = fi / fps
        result, xy = loc.localize(frame)
        if not result.get('success') or xy is None:
            fi += STEP_FRAMES
            continue
        raw_x, raw_y = float(xy[0]), float(xy[1])
        inl = int(result.get('num_inliers', 0) or 0)
        sm = smoother.update(raw_x, raw_y, ts, inl, measured_heading=None)
        if len(sm) == 2:
            x, y = sm
        else:
            x, y, _ = sm
        if x is None:
            fi += STEP_FRAMES
            continue
        route = compute_navigation_route(FLOOR, x, y, DEST, FLOOR)
        if not route or not route.get('path_coords'):
            log(f'f{fi} pos=({x:.0f},{y:.0f}) inl={inl} NO ROUTE')
            fi += STEP_FRAMES
            continue
        pc = route['path_coords']
        nt = nav.next_turn_info(x, y, pc)
        bend = nav.path_turn_angle(x, y, pc)
        first = [(round(a), round(b)) for a, b in pc[:4]]
        ntxt = f"{nt['dir']:+d}{'R' if nt['dir']>0 else 'L'}@{nt['dist']:.0f}" if nt else 'none'
        log(f'f{fi} pos=({x:.0f},{y:.0f}) inl={inl} nextturn={ntxt} bend={bend:.0f} path[:4]={first}')
        fi += STEP_FRAMES

    cap.release()
    log('DONE')


if __name__ == '__main__':
    main()

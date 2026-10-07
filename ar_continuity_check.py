"""Do the arrows carry over between updates, or get replaced as a batch?

Pinned floor arrows should behave like paint: as the walker advances the
nearest one drops out of view and a new one appears at the far end, while the
ones in between stay exactly where they were. What is reported instead is all
of them vanishing together and a fresh set appearing.

Each station has a stable identity - its index on the route's fixed arc grid -
so tracking those indices frame to frame shows directly whether the set slides
by one or is swapped wholesale.
"""
import math

import numpy as np
import cv2

from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.video_processor import _sticky_route
from services.ar_service import (build_ar_world_debug, _arc_table, _user_arc,
                                 CHEVRON_SPACING_PX)
from core.smoothing import create_smoother
from core.ar_geometry import FloorProjector, M_PER_PX
import localization_config as lc

VIDEO = 'D:/video/floor5_2.mp4'
DEST = '510'
FLOOR = 'floor5'
FPS = 59.94
INTERVAL_S = 1.5
START_S, END_S = 8.0, 46.0


class _Session:
    active_turn = None
    route_cache = None
    ar_hold = None
    ar_last_ts = None
    ar_step_s = None


def main():
    print('init...', flush=True)
    initialize_system(); set_active_floor(FLOOR)
    loc = state.localizer
    proj = FloorProjector(loc.H_matrix, loc.floor_config)
    K = np.asarray(loc.K, float)
    smoother = create_smoother(lc.SMOOTHER_CONFIG['position'])
    session = _Session()
    cap = cv2.VideoCapture(VIDEO)
    step = int(round(INTERVAL_S * FPS))

    print(f'\n{"t(s)":>6} {"here_px":>8} {"drawn station k":>26}  {"carried":>8}  note')
    prev = set()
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
            print(f'{ts:>6.1f} {"":>8} {"":>26}  {"":>8}  no fix')
            prev = set()
            fi += step
            continue

        route = _sticky_route(session, FLOOR, x, y, DEST, FLOOR)
        pc = route['path_coords'] if route else []
        payload, why = build_ar_world_debug(
            loc, FLOOR, result.get('pose'), x, y, pc,
            int(result.get('num_inliers', 0) or 0),
            image_size=(frame.shape[1], frame.shape[0]),
            reproj_error=result.get('median_reproj_error'))
        if not payload or len(pc) < 2:
            print(f'{ts:>6.1f} {"":>8} {"":>26}  {"":>8}  {why}')
            prev = set()
            fi += step
            continue

        cum = _arc_table(pc)
        cam_px = proj.camera_floor_px(np.asarray(payload['R'], float),
                                      np.asarray(payload['t'], float))
        here = _user_arc(pc, cum, float(cam_px[0]), float(cam_px[1]))

        # Recover each drawn arrow's station index from its world position.
        ks = []
        for poly in payload['chevrons']:
            centre = np.asarray(poly, float).mean(axis=0)
            px_map = proj.world_to_floor_px(centre)
            s = _user_arc(pc, cum, float(px_map[0]), float(px_map[1]))
            ks.append(int(round(s / CHEVRON_SPACING_PX)))
        cur = set(ks)
        carried = len(cur & prev)
        note = ''
        if prev and carried == 0:
            note = 'WHOLE SET REPLACED'
        elif prev:
            note = f'+{len(cur - prev)} new, -{len(prev - cur)} gone'
        print(f'{ts:>6.1f} {here:>8.1f} {str(sorted(ks)):>26}  {carried:>8}  {note}')
        prev = cur
        fi += step
    cap.release()
    print('\nDONE')


if __name__ == '__main__':
    main()

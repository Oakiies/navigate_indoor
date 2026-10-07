"""Why does the trail start 26 m away when the near floor is plainly in frame?

Prints every candidate station for one frame with its distance, where it
projects, and which test accepted or rejected it - so the answer comes from the
gates themselves rather than from inference about them.
"""
import math

import numpy as np
import cv2

from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.video_processor import _sticky_route
from services.ar_service import chevron_anchors, _first_visible_index
from core.smoothing import create_smoother
from core import navigation as nav
from core.ar_geometry import FloorProjector, M_PER_PX
import localization_config as lc

VIDEO = 'D:/video/floor5_2.mp4'
DEST = '510'
FLOOR = 'floor5'
FPS = 59.94
TARGETS_S = [67.5, 69.0, 70.5, 72.0]


class _Session:
    active_turn = None
    route_cache = None


def main():
    print('init...', flush=True)
    initialize_system(); set_active_floor(FLOOR)
    loc = state.localizer
    proj = FloorProjector(loc.H_matrix, loc.floor_config)
    K = np.asarray(loc.K, float)
    smoother = create_smoother(lc.SMOOTHER_CONFIG['position'])
    session = _Session()
    cap = cv2.VideoCapture(VIDEO)

    step = int(round(1.5 * FPS))
    fi = int(4.0 * FPS)
    x = y = None
    result = frame = None
    pending = sorted(TARGETS_S)
    while fi <= int(max(TARGETS_S) * FPS) + step:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            break
        result, xy = loc.localize(frame)
        if result.get('success') and xy is not None:
            sm = smoother.update(float(xy[0]), float(xy[1]), fi / FPS,
                                 int(result.get('num_inliers', 0) or 0),
                                 measured_heading=result.get('heading'))
            if len(sm) >= 2 and sm[0] is not None:
                x, y = sm[0], sm[1]
        if pending and fi / FPS >= pending[0] and x is not None:
            report(loc, proj, K, session, x, y, result, frame, pending.pop(0))
        fi += step
    cap.release()
    return


def report(loc, proj, K, session, x, y, result, frame, TARGET_S):
    h, w = frame.shape[:2]
    R = np.asarray(result['pose']['R'], float)
    t = np.asarray(result['pose']['t'], float).reshape(3)
    rvec, _ = cv2.Rodrigues(R)
    route = _sticky_route(session, FLOOR, x, y, DEST, FLOOR)
    pc = route['path_coords']
    cam_px = proj.camera_floor_px(R, t)

    print(f'\nt={TARGET_S}s  user=({x:.1f},{y:.1f})  camera_px=({cam_px[0]:.1f},{cam_px[1]:.1f})')
    print(f'route length {nav.remaining_path_length(x, y, pc)*M_PER_PX:.1f} m, '
          f'{len(pc)} vertices; image {w}x{h}, principal ({K[0,2]:.0f},{K[1,2]:.0f})')

    from services.ar_service import (_arc_table, _user_arc, _lateral_offset,
                                     CHEVRON_SPACING_PX, MAX_CHEVRONS,
                                     CORNER_CLEARANCE_PX)
    cum = _arc_table(pc)
    here = _user_arc(pc, cum, float(cam_px[0]), float(cam_px[1]))
    best_i, projpt = nav._nearest_on_path(float(cam_px[0]), float(cam_px[1]), pc)
    off, (nx, ny) = _lateral_offset(float(cam_px[0]), float(cam_px[1]), pc)
    nt = nav.next_turn_info(float(cam_px[0]), float(cam_px[1]), pc)
    print(f'\nroute vertices: {[(round(p[0]),round(p[1])) for p in pc]}')
    print(f'arc table     : {[round(c,1) for c in cum]}  total {cum[-1]:.1f}px')
    print(f'camera projects onto segment {best_i} at ({projpt[0]:.1f},{projpt[1]:.1f})')
    print(f'here = {here:.1f}px   spacing {CHEVRON_SPACING_PX}px   '
          f'k0 = {int(math.floor(here/CHEVRON_SPACING_PX))+1}')
    print(f'lateral offset = {off:.1f}px along ({nx:+.2f},{ny:+.2f})')
    print(f'next turn: {nt}')

    anchors = chevron_anchors(float(cam_px[0]), float(cam_px[1]), pc)
    print(f'\n{len(anchors)} candidate stations:')
    print(f'  {"#":>2} {"map px":>16} {"dist_m":>7} {"img_x":>7} {"img_y":>7}  verdict')
    lo_y = h * (1.0 - 0.06)
    for i, (px, py) in enumerate(anchors):
        world = proj.floor_point(px, py)
        cam = to_cam = (R @ world + t)
        d = float(np.linalg.norm(cam)) * proj.metres_per_unit
        if cam[2] <= 0:
            print(f'  {i:>2} ({px:7.1f},{py:7.1f}) {d:>7.1f} {"":>7} {"":>7}  behind camera')
            continue
        uv = cv2.projectPoints(world.reshape(1, 3), rvec, t, K, np.zeros(4))[0].reshape(-1)
        why = 'VISIBLE'
        if not (0 <= uv[0] < w):
            why = 'x outside frame'
        elif uv[1] >= lo_y:
            why = f'y below cut ({lo_y:.0f})'
        print(f'  {i:>2} ({px:7.1f},{py:7.1f}) {d:>7.1f} {uv[0]:>7.0f} {uv[1]:>7.0f}  {why}')

    start = _first_visible_index(anchors, proj, R, t, K, w, h)
    print(f'\n_first_visible_index -> {start}')


if __name__ == '__main__':
    main()

"""UX timing check: run floor5_2 -> 510, simulate the frontend turn logic
(TURN_FAR / TURN_NEAR / hold), and report the REAL distance to the corner at the
moment the AR starts / stops telling the user to turn."""
import cv2, math
from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.nav_service import compute_navigation_route
from core.smoothing import create_smoother
from core import navigation as nav
from services.video_processor import _sticky_turn

VIDEO, DEST, FLOOR, STEP = 'D:/Shared/floor5_2.mp4', 'Restroom 1', 'floor5', 90
# frontend constants (keep in sync with ar_view.js)
TURN_FAR, TURN_NEAR, HOLD_S, THRESH = 70.0, 22.0, 0.8, 0.35


class _Sess:
    active_turn = None
OUT = open('ar_ux.log', 'w', encoding='utf-8')


def log(s):
    print(s, flush=True); OUT.write(s + '\n'); OUT.flush()


def main():
    log('init...')
    initialize_system(); set_active_floor(FLOOR)
    loc = state.localizer
    sm = create_smoother({'type': 'kalman'})
    cap = cv2.VideoCapture(VIDEO); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 60.0

    curveW = 0.0; last_dir = 0; hold_until = -1.0; prev_on = False; sess = _Sess()
    fi = 0
    while fi < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read()
        if not ok:
            break
        ts = fi / fps
        res, xy = loc.localize(fr)
        if not res.get('success') or xy is None:
            fi += STEP; continue
        s = sm.update(float(xy[0]), float(xy[1]), ts, int(res.get('num_inliers', 0) or 0), measured_heading=None)
        x, y = (s[0], s[1]) if len(s) >= 2 else (None, None)
        if x is None:
            fi += STEP; continue
        route = compute_navigation_route(FLOOR, x, y, DEST, FLOOR)
        pc = route['path_coords'] if route else []
        nt = _sticky_turn(sess, x, y, nav.next_turn_info(x, y, pc)) if pc else None

        depth = nt['dist'] if nt else float('inf')
        dir_ = nt['dir'] if nt else 0
        realdist = math.hypot(x - nt['at'][0], y - nt['at'][1]) if nt else float('inf')
        targetW = 0.0 if depth == float('inf') else max(0.0, min(1.0, (TURN_FAR - depth) / (TURN_FAR - TURN_NEAR)))

        # hold (same as frontend)
        if targetW > THRESH and dir_ != 0:
            last_dir = dir_; hold_until = ts + HOLD_S
        elif ts < hold_until and last_dir != 0:
            dir_ = last_dir; targetW = max(targetW, 0.7)
        curveW += (targetW - curveW) * 0.6      # ~converged between SSE frames
        on = curveW > THRESH and dir_ != 0

        atxt = f"corner=({nt['at'][0]:.0f},{nt['at'][1]:.0f})" if nt and 'at' in nt else ''
        tag = ''
        if on and not prev_on:
            tag = f'   <<< BANNER ON  ({"RIGHT" if dir_>0 else "LEFT"})  realdist={realdist:.0f}px {atxt}'
        elif not on and prev_on:
            tag = f'   <<< BANNER OFF realdist={realdist:.0f}px'
        prev_on = on
        log(f'f{fi} pos=({x:.0f},{y:.0f}) pathdist={depth if depth!=float("inf") else -1:.0f} '
            f'realdist={realdist if realdist!=float("inf") else -1:.0f} curveW={curveW:.2f} on={int(on)}{tag}')
        fi += STEP
    cap.release(); log('DONE')


if __name__ == '__main__':
    main()

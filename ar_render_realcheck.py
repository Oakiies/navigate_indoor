"""Render the REAL frontend turn-card/straight-cue logic (mirrors ar_view.js)
onto real video frames, for a segment where the walker's actual recorded path
really does execute a left-then-right turn (floor5_2.mp4, verified via
ar_walk_test.py against DEST=510). This is a visual sanity check that the
AR guidance is correctly synced to what the camera is really seeing/doing,
not just a synthetic geometry check.

Run from navigate_indoor/:  .venv/Scripts/python.exe ar_render_realcheck.py
"""
import cv2
import numpy as np
from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.nav_service import compute_navigation_route
from core.smoothing import create_smoother
from core import navigation as nav

VIDEO = 'uploads/floor5_2.mp4'
DEST = '510'
FLOOR = 'floor5'
OUT = '_ar_realcheck'
FPS = 60.0

# Frames chosen to show: far-left-turn, near-left-turn (imminent), just-past
# (now right-turn far), near-right-turn (imminent), and straight-after.
FRAMES = [2880, 3060, 3120, 4020, 4140]

TURN_FAR, TURN_NEAR = 70.0, 22.0

import os
os.makedirs(OUT, exist_ok=True)


def draw_turn_card(frame, dir_, depth):
    h, w = frame.shape[:2]
    card_h = int(h * 0.12)
    label = 'TURN RIGHT' if dir_ > 0 else 'TURN LEFT'
    color = (60, 60, 240) if depth < 25 else (60, 170, 245)   # BGR: red / amber
    card_w = int(w * 0.62)
    bx, by = (w - card_w) // 2, int(h * 0.05)
    overlay = frame.copy()
    cv2.rectangle(overlay, (bx, by), (bx + card_w, by + card_h), (25, 20, 15), -1)
    frame[:] = cv2.addWeighted(overlay, 0.82, frame, 0.18, 0)
    cv2.rectangle(frame, (bx, by), (bx + 8, by + card_h), color, -1)
    # elbow arrow
    ax, ay, s = bx + int(card_h * 0.55), by + card_h // 2, int(card_h * 0.32)
    d = 1 if dir_ > 0 else -1
    p1 = (ax - d * int(s * 0.1), ay + int(s * 0.9))
    p2 = (ax - d * int(s * 0.1), ay - int(s * 0.15))
    p3 = (ax + d * int(s * 0.7), ay - int(s * 0.15))
    cv2.line(frame, p1, p2, color, max(6, int(s * 0.45)), cv2.LINE_AA)
    cv2.line(frame, p2, p3, color, max(6, int(s * 0.45)), cv2.LINE_AA)
    hx, hy, hs = ax + d * int(s * 0.7), ay - int(s * 0.15), int(s * 0.65)
    tri = np.array([[hx + d * hs, hy], [hx - d * hs // 3, hy - hs], [hx - d * hs // 3, hy + hs]], np.int32)
    cv2.fillConvexPoly(frame, tri, color)
    cv2.putText(frame, label, (bx + card_h + 14, by + card_h // 2 + 10),
                cv2.FONT_HERSHEY_SIMPLEX, card_h / 55, (255, 255, 255), max(2, card_h // 28), cv2.LINE_AA)
    cv2.putText(frame, f'{depth:.0f}px -> {depth*0.181:.1f}m to corner', (bx + 12, by + card_h + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def draw_straight_cue(frame):
    h, w = frame.shape[:2]
    cx, top = w // 2, int(h * 0.07)
    cw = max(min(int(w * 0.16), 100), 60)
    for i in range(3):
        y = top + i * int(cw * 0.42)
        pts = np.array([[cx - cw // 2, y + int(cw * 0.42)], [cx, y], [cx + cw // 2, y + int(cw * 0.42)]], np.int32)
        cv2.polylines(frame, [pts], False, (140, 220, 90), 10, cv2.LINE_AA)
    cv2.putText(frame, 'GO STRAIGHT / TRONG PAI', (cx - 170, top + 3 * int(cw * 0.42) + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    print('init...', flush=True)
    initialize_system(); set_active_floor(FLOOR)
    loc = state.localizer
    cap = cv2.VideoCapture(VIDEO)

    for target in FRAMES:
        # Fresh smoother per target, warmed up on the ~10 frames immediately
        # before it (needs 5 sequential updates to initialize) — far cheaper
        # than localizing every frame across the whole multi-hundred-frame gap.
        smoother = create_smoother({'type': 'kalman'})
        warm = list(range(max(0, target - 24), target + 1, 3))
        if warm[-1] != target:
            warm.append(target)
        x = y = None
        frame = None
        for fi in warm:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                continue
            ts = fi / FPS
            result, xy = loc.localize(frame)
            if result.get('success') and xy is not None:
                sm = smoother.update(float(xy[0]), float(xy[1]), ts, int(result.get('num_inliers', 0) or 0), measured_heading=None)
                if len(sm) >= 2 and sm[0] is not None:
                    x, y = sm[0], sm[1]
        fi = target
        if x is None:
            print(f'f{fi}: no smoothed position yet'); continue
        route = compute_navigation_route(FLOOR, x, y, DEST, FLOOR)
        pc = route['path_coords'] if route else []
        nt = nav.next_turn_info(x, y, pc) if pc else None

        vis = frame.copy()
        if nt and nt['dist'] < TURN_FAR:
            draw_turn_card(vis, nt['dir'], nt['dist'])
            tag = f"TURN {'RIGHT' if nt['dir']>0 else 'LEFT'} @ {nt['dist']:.0f}px"
        else:
            draw_straight_cue(vis)
            tag = 'STRAIGHT'
        cv2.putText(vis, f'f{fi}  pos=({x:.0f},{y:.0f})  {tag}', (20, vis.shape[0] - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        outp = f'{OUT}/f{fi}.jpg'
        cv2.imwrite(outp, vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f'f{fi}: pos=({x:.0f},{y:.0f}) {tag}  -> {outp}')

    cap.release()
    print('DONE')


if __name__ == '__main__':
    main()

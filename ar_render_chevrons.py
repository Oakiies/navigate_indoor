"""Pixel-registered chevron-trail AR overlay (like the reference ZTE demo,
example/Case_2_video.mp4) — a sequence of discrete arrow chevrons laid flat
on the REAL floor, projected through the real per-frame camera pose.

Offline renderer used to validate the geometry against real video before the
same numbers drive the live three.js overlay. All sizes/heights come from
core.ar_geometry, which converts metres through the map's measured scale — see
that module for why hand-tuned "world unit" constants were wrong.

Run from navigate_indoor/:  .venv/Scripts/python.exe ar_render_chevrons.py
"""
import math
import os
import numpy as np
import cv2

from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.nav_service import compute_navigation_route
from core.smoothing import create_smoother
from core import navigation as nav
from core.ar_geometry import FloorProjector, to_camera
from services.ar_service import chevron_anchors, MAX_CHEVRONS, NEAR_CLIP_M

VIDEO = 'uploads/floor5_2.mp4'
DEST = '510'
FLOOR = 'floor5'
OUT = '_ar_chevrons'
FPS = 60.0

FRAMES = [2760, 2820, 2880, 2940, 3000, 3060, 3480, 3780, 3960, 4020, 4080, 4140]

os.makedirs(OUT, exist_ok=True)


# The live path and this renderer must agree, or what gets verified here is not
# what ships — so the anchor logic comes from services.ar_service, not a copy.
chevron_lookahead_points = chevron_anchors


def build_projector(loc):
    """(K, FloorProjector) for the active floor."""
    return np.asarray(loc.K, float), FloorProjector(loc.H_matrix, loc.floor_config)


def chevron_tangent(center_pts, i):
    """Floor-plan unit tangent at anchor i, from its neighbours."""
    n = len(center_pts)
    a = center_pts[max(i - 1, 0)]
    b = center_pts[min(i + 1, n - 1)]
    tx, ty = b[0] - a[0], b[1] - a[1]
    L = math.hypot(tx, ty) or 1.0
    return tx / L, ty / L


def render_payload(frame, payload):
    """Draw exactly the geometry the browser would draw.

    Takes the same ar_world payload the frontend receives and projects its
    world-space polygons. Earlier versions of this renderer picked their own
    anchors, so the pictures used to check the overlay were not showing what
    the app actually sends - the anchor selection and visibility rules live in
    services.ar_service, and reimplementing them here meant verifying the wrong
    thing.
    """
    out = frame.copy()
    if not payload or not payload.get('chevrons'):
        return out
    fx, fy, cx, cy = payload['K']
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    R = np.asarray(payload['R'], float)
    t = np.asarray(payload['t'], float).reshape(3)
    rvec, _ = cv2.Rodrigues(R)

    is_marker = payload.get('marker')
    colour = (60, 200, 255) if is_marker else (255, 210, 40)   # BGR: amber / cyan
    # A held frame is redrawn from a slightly stale pose; fade it so it reads as
    # losing confidence, matching what the browser does.
    conf = 1.0 - min(1.0, max(0.0, float(payload.get('heldAge') or 0.0))) * 0.75
    alphas = payload.get('alphas')
    n = len(payload['chevrons'])
    for i, poly_world in enumerate(payload['chevrons']):
        pw = np.asarray(poly_world, float)
        img, _ = cv2.projectPoints(pw, rvec, t, K, np.zeros(4))
        img = img.reshape(-1, 2)
        if np.any(~np.isfinite(img)):
            continue
        # Per-arrow opacity from the service, so arrows fade in at the far end
        # and out as they are reached instead of appearing and vanishing whole.
        if alphas is not None and i < len(alphas):
            alpha = alphas[i] * conf
        else:
            alpha = (0.95 if is_marker else max(0.35, 1.0 - (i / max(1, n - 1)) * 0.6)) * conf
        if alpha <= 0.01:
            continue
        poly = img.astype(np.int32)
        overlay = out.copy()
        # Both shapes are concave arrows now, so fillConvexPoly would bridge the
        # notches beside the shaft and paint a blob instead of an arrow.
        cv2.fillPoly(overlay, [poly], colour)
        out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
    return out


def main():
    print('init...', flush=True)
    initialize_system(); set_active_floor(FLOOR)
    loc = state.localizer
    K, proj = build_projector(loc)
    print(f'scale: 1 world unit = {proj.metres_per_unit:.3f} m   '
          f'floor drop = {proj.drop:.3f} units ({proj.camera_height_m} m)', flush=True)
    cap = cv2.VideoCapture(VIDEO)

    for target in FRAMES:
        smoother = create_smoother({'type': 'kalman'})
        warm = list(range(max(0, target - 24), target + 1, 3))
        if warm[-1] != target:
            warm.append(target)
        x = y = None
        frame = None
        result = None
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
        if not pc:
            print(f'f{fi}: no route'); continue
        center = chevron_lookahead_points(x, y, pc)

        vis = render_chevrons(frame, result['pose'], K, proj, center)
        cv2.putText(vis, f'f{fi}  pos=({x:.0f},{y:.0f})', (20, vis.shape[0] - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        outp = f'{OUT}/f{fi}.jpg'
        cv2.imwrite(outp, vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f'f{fi}: pos=({x:.0f},{y:.0f})  chevrons drawn -> {outp}')

    cap.release()
    print('DONE')


if __name__ == '__main__':
    main()

"""POC: true-AR — project the route centreline onto the REAL video floor.

The stored _ar_project_ribbon maps path (floor-plan px) -> world ON the camera-
trajectory plane (~eye height) -> image, so it lands at the horizon. Here we
additionally shift each world point DOWN the plane normal by DROP (camera height
above the floor, world units) so it lands on the FLOOR. We sweep DROP on one
good-pose frame and montage the results so we can see which value lands the
ribbon on the walkway.

Run from navigate_indoor/:  py poc_true_ar/render_floor_ar.py
"""
import sys, os, math, contextlib
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.floor_service import initialize_system, set_active_floor
from services.localizer_service import get_or_create_comparison_localizer
import core.navigation as nav

VIDEO = 'uploads/floor5_2.mp4'
DEST = '508'
OUT = os.path.dirname(os.path.abspath(__file__))
DROPS = [0.4, 0.8, 1.2, 1.6, 2.0, 2.5]   # world units to drop toward floor
FIX_FRAME = 1424                          # reuse the known corridor frame (fast)


def path_coords_to(loc, xy):
    pn, end = loc.navigate(xy, DEST)
    if not pn:
        return []
    out = []
    for nid in pn:
        nd = loc.nodes.get(nid) or loc.nodes.get(str(nid))
        if not nd:
            continue
        x = nd.get('x') if isinstance(nd, dict) else None
        y = nd.get('y') if isinstance(nd, dict) else None
        if x is None and isinstance(nd, dict):
            p = nd.get('position') or nd.get('pixel') or {}
            x, y = p.get('x'), p.get('y')
        if x is not None:
            out.append((float(x), float(y)))
    return out


def project(loc, pose, center, drop, half_w=11.0):
    K = np.asarray(loc.K, float); R = np.asarray(pose['R'], float)
    t = np.asarray(pose['t'], float).reshape(3)
    rvec, _ = cv2.Rodrigues(R)
    fc = loc.floor_config
    Hinv = np.linalg.inv(np.asarray(loc.H_matrix, float))
    tc = np.asarray(fc['traj_center'], float)
    v1 = np.asarray(fc['floor_v1'], float); v2 = np.asarray(fc['floor_v2'], float)
    # align_floor_plane() stores floor_normal already sign-corrected to point UP
    # (normal[1] forced >= 0). cross(v1, v2) has an ARBITRARY sign (depends on
    # PCA's arbitrary component signs) and is not guaranteed to agree — for
    # floor5 it happens to equal floor_normal (i.e. also UP), which is why
    # "+n = down toward floor" was actually pushing the ribbon onto the
    # ceiling. Use the authoritative stored normal and go DOWN by negating it.
    up = np.asarray(fc['floor_normal'], float); up = up / (np.linalg.norm(up) + 1e-9)

    def to_world(px, py):
        fp = Hinv @ np.array([px, py, 1.0]); fp = fp[:2] / fp[2]
        return tc + fp[0] * v1 + fp[1] * v2 + drop * up  # +up = down toward floor (verified empirically — see poc_true_ar notes)

    N = len(center); world = []
    for i in range(N):
        a = center[max(i-1, 0)]; b = center[min(i+1, N-1)]
        tx, ty = b[0]-a[0], b[1]-a[1]; L = math.hypot(tx, ty) or 1.0
        px, py = -ty/L, tx/L; cx, cy = center[i]
        world.append(to_world(cx+px*half_w, cy+py*half_w))
        world.append(to_world(cx-px*half_w, cy-py*half_w))
    world = np.asarray(world, float)
    cam = (R @ world.T + t.reshape(3, 1)).T
    front = cam[:, 2] > 0.05
    img, _ = cv2.projectPoints(world, rvec, t, K, np.zeros(4))
    return img.reshape(-1, 2), front


def draw(frame, img, front, color=(80, 220, 90)):
    out = frame.copy(); N = len(img)//2
    L = [img[2*i] for i in range(N)]; Rr = [img[2*i+1] for i in range(N)]
    fr = [front[2*i] and front[2*i+1] for i in range(N)]
    poly = []
    for i in range(N):
        if fr[i]:
            poly.append(np.array([L[i], Rr[i]], np.float32))
    for i in range(N-1):
        if fr[i] and fr[i+1]:
            quad = np.array([L[i], Rr[i], Rr[i+1], L[i+1]], np.int32)
            cv2.fillConvexPoly(out, quad, color)
    return cv2.addWeighted(out, 0.45, frame, 0.55, 0)


def main():
    print("init...", flush=True)
    with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
        initialize_system(); set_active_floor('floor5')
        loc = get_or_create_comparison_localizer('floor5')
    cap = cv2.VideoCapture(VIDEO); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = int(1.5*fps); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Pick a frame where the camera looks DOWN the corridor (floor visible ahead):
    # score = how many centreline points project IN FRONT and ON-SCREEN at DROP=1.
    Wimg = float(loc.K[0, 2] * 2.0); Himg = float(loc.K[1, 2] * 2.0)
    best = None; best_score = -1; fi = FIX_FRAME if FIX_FRAME else step*2
    while fi < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read()
        if not ok: break
        with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
            res, xy = loc.localize(fr)
        if res.get('success') and (res.get('num_inliers', 0) or 0) >= 40 and xy is not None:
            pc = path_coords_to(loc, xy)
            if len(pc) >= 2:
                center = nav.path_points_ahead(xy[0], xy[1], pc, step=15.0, maxf=170.0)
                if len(center) >= 4:
                    img, front = project(loc, res['pose'], center, 1.0)
                    on = sum(1 for i in range(len(img))
                             if front[i] and 0 <= img[i][0] < Wimg and 0 <= img[i][1] < Himg)
                    if on > best_score:
                        best_score = on
                        best = (fi, fr.copy(), res['pose'], xy, res.get('num_inliers'), center)
        if FIX_FRAME:
            break
        fi += step
    if best is None:
        print("no good frame found"); return
    fi, frame, pose, xy, inl, center = best
    print(f"best corridor frame {fi}: on-screen pts={best_score}/{2*len(center)}", flush=True)
    print(f"good frame {fi}: inliers={inl} pos=({xy[0]:.0f},{xy[1]:.0f}) center_pts={len(center)}", flush=True)

    tiles = []
    for drop in DROPS:
        img, front = project(loc, pose, center, drop)
        vis = draw(frame, img, front)
        cv2.putText(vis, f"DROP={drop}", (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        tiles.append(cv2.resize(vis, (640, 360)))
    row1 = np.hstack(tiles[:3]); row2 = np.hstack(tiles[3:])
    montage = np.vstack([row1, row2])
    p = os.path.join(OUT, 'drop_sweep.jpg')
    cv2.imwrite(p, montage)
    print("saved", p, flush=True)


if __name__ == '__main__':
    main()

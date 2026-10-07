"""Render the true-AR ribbon (projected with each frame's real pose) onto
extracted video frames, so we can SEE whether the AR lies on the floor / turns
with the real corridor. Output: _kf/ar_<frame>.jpg"""
import os, cv2, numpy as np
from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.nav_service import compute_navigation_route
from core import navigation as nav
import math


def project_lenient(loc, pose, center, half_w=18.0):
    """Project ground rails, keeping only the contiguous run of samples that are
    in FRONT of the camera (camZ > 0.1). Drops the near-degenerate / behind
    points instead of rejecting the whole frame."""
    if not pose or pose.get('R') is None or len(center) < 2:
        return None
    K = np.asarray(loc.K, float); H = np.asarray(loc.H_matrix, float); fc = loc.floor_config
    if K is None or H is None or fc is None:
        return None
    R = np.asarray(pose['R'], float); t = np.asarray(pose['t'], float).reshape(3)
    rvec, _ = cv2.Rodrigues(R)
    Hinv = np.linalg.inv(H); tc = np.array(fc['traj_center'], float)
    v1 = np.array(fc['floor_v1'], float); v2 = np.array(fc['floor_v2'], float)
    def tw(px, py):
        fp = Hinv @ np.array([px, py, 1.0]); fp = fp[:2] / fp[2]
        return tc + fp[0] * v1 + fp[1] * v2
    n = len(center); worldL = []; worldR = []
    for i in range(n):
        a = center[max(i - 1, 0)]; b = center[min(i + 1, n - 1)]
        tx, ty = b[0] - a[0], b[1] - a[1]; L = math.hypot(tx, ty) or 1.0
        px, py = -ty / L, tx / L; cx, cy = center[i]
        worldL.append(tw(cx + px * half_w, cy + py * half_w))
        worldR.append(tw(cx - px * half_w, cy - py * half_w))
    rails = []
    for i in range(n):
        zL = (R @ worldL[i] + t)[2]; zR = (R @ worldR[i] + t)[2]
        if zL < 0.1 or zR < 0.1:
            if rails: break          # end of the contiguous front run
            else: continue           # skip leading near/behind points
        iL, _ = cv2.projectPoints(worldL[i].reshape(1, 3), rvec, t, K, np.zeros(4))
        iR, _ = cv2.projectPoints(worldR[i].reshape(1, 3), rvec, t, K, np.zeros(4))
        rails.append([float(iL[0, 0, 0]), float(iL[0, 0, 1]), float(iR[0, 0, 0]), float(iR[0, 0, 1])])
    return {'rails': rails} if len(rails) >= 2 else None

VIDEO = 'D:/Shared/floor5_2.mp4'
DEST = '510'
FRAMES = [1710, 2880, 2970, 3510, 3870, 4050, 5220, 16560]
OUT = r'D:\wayfindar\navigate_indoor\_kf'
os.makedirs(OUT, exist_ok=True)


def put(img, text, y, color):
    cv2.putText(img, text, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, text, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)


def main():
    print('init...', flush=True)
    initialize_system(); set_active_floor('floor5')
    loc = state.localizer
    cap = cv2.VideoCapture(VIDEO)

    for fi in FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        result, xy = loc.localize(frame)
        if not result.get('success') or xy is None:
            put(frame, f'f{fi}  LOCALIZE FAIL', 60, (60, 60, 240))
            _save(frame, fi); continue

        x, y = float(xy[0]), float(xy[1])
        inl = int(result.get('num_inliers', 0) or 0)
        route = compute_navigation_route('floor5', x, y, DEST, 'floor5')
        pc = route['path_coords'] if route else []
        nt = nav.next_turn_info(x, y, pc) if pc else None
        center = nav.path_points_ahead(x, y, pc) if pc else []
        proj = project_lenient(loc, result.get('pose'), center) if center else None

        ntxt = 'STRAIGHT' if not nt else (('TURN RIGHT' if nt['dir'] > 0 else 'TURN LEFT') + f" @{nt['dist']:.0f}px")
        col = (120, 220, 120) if not nt else ((60, 170, 245) if nt['dist'] >= 45 else (60, 60, 240))  # BGR

        if proj and proj.get('rails'):
            rails = proj['rails']
            Lp = [(int(r[0]), int(r[1])) for r in rails]
            Rp = [(int(r[2]), int(r[3])) for r in rails]
            poly = np.array(Lp + Rp[::-1], np.int32)
            ov = frame.copy()
            cv2.fillPoly(ov, [poly], col)
            frame = cv2.addWeighted(ov, 0.4, frame, 0.6, 0)
            C = [(int((r[0] + r[2]) / 2), int((r[1] + r[3]) / 2)) for r in rails]
            for i in range(len(C) - 1):
                cv2.line(frame, C[i], C[i + 1], (255, 255, 255), 2, cv2.LINE_AA)
            for i in range(len(Lp) - 1):
                cv2.line(frame, Lp[i], Lp[i + 1], col, 3, cv2.LINE_AA)
                cv2.line(frame, Rp[i], Rp[i + 1], col, 3, cv2.LINE_AA)
            tag = 'AR ribbon projected (true-AR)'
        else:
            tag = 'AR: pose too weak to project (would HOLD)'

        put(frame, f'f{fi}  pos=({x:.0f},{y:.0f})  inl={inl}', 60, (255, 255, 255))
        put(frame, f'{ntxt}', 110, col)
        put(frame, tag, 160, (200, 200, 200))
        _save(frame, fi)
    cap.release()
    print('DONE', flush=True)


def _save(frame, fi):
    out = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2))
    p = os.path.join(OUT, f'ar_{fi}.jpg')
    print('write', p, cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 85]), flush=True)


if __name__ == '__main__':
    main()

"""Why does the AR overlay appear in bursts and then vanish?

Counts, over a real walk, which gate suppresses the world-registered overlay on
each frame, and how long the resulting gaps last. A gap of one or two frames is
invisible; a run of ten reads as the overlay "dropping out", so the run lengths
matter as much as the totals.
"""
import collections

import numpy as np
import cv2

from services.floor_service import initialize_system, set_active_floor
from services.state import state
from services.video_processor import _sticky_route
from services.ar_service import build_ar_world_debug, MIN_INLIERS
from core.smoothing import create_smoother
import localization_config as lc

VIDEO = 'uploads/floor5_2.mp4'
DEST = '510'
FLOOR = 'floor5'
FPS = 60.0
# Whole walk, ~1 sample/second. An earlier version covered only frames
# 2500-4300 - a well-localized 30 s stretch out of a 332 s video - and the 90%
# coverage it reported was not representative of the route.
START, END, STEP = 0, 19800, 60


class _Session:
    active_turn = None
    route_cache = None


def _route_bucket(loc, result, x, y, pc):
    """Is the route ahead of the camera, off to the side, or behind it?"""
    import math
    from core.ar_geometry import FloorProjector, camera_forward
    from core import navigation as nav
    if len(pc) < 2:
        return 'no_route'
    proj = FloorProjector(loc.H_matrix, loc.floor_config)
    best_i, feet = nav._nearest_on_path(x, y, pc)
    ahead = nav._forward_point(pc, best_i, feet, 25.0)
    dx, dy = ahead[0] - feet[0], ahead[1] - feet[1]
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return 'no_route'
    rd = proj.direction(feet[0], feet[1], dx / L, dy / L)
    fwd = camera_forward(np.asarray(result['pose']['R'], float))
    ang = math.degrees(math.acos(float(np.clip(np.dot(rd, fwd), -1, 1))))
    return 'route_ahead' if ang < 60 else ('route_behind' if ang > 120 else 'route_side')


def _why_clipped(loc, result, x, y, pc, fi):
    """Diagnose a frame the near clip rejected: where is it and how close were
    the anchors really? Guessing at this has been wrong repeatedly."""
    from services.ar_service import chevron_anchors, NEAR_CLIP_M, _tangent
    from core.ar_geometry import FloorProjector, to_camera
    from core import navigation as nav

    proj = FloorProjector(loc.H_matrix, loc.floor_config)
    R = np.asarray(result['pose']['R'], float)
    t = np.asarray(result['pose']['t'], float).reshape(3)
    # Same origin build_ar_world uses, or this reports anchors that were never
    # the ones rejected.
    cam_px = proj.camera_floor_px(R, t)
    anchors = chevron_anchors(float(cam_px[0]), float(cam_px[1]), pc)
    nt = nav.next_turn_info(x, y, pc)
    depths_m, behind = [], 0
    for i in range(len(anchors)):
        px, py = anchors[i]
        d = to_camera(proj.floor_point(px, py), R, t)[0, 2] * proj.metres_per_unit
        depths_m.append(d)
        dx, dy = _tangent(anchors, i)
        if np.any(to_camera(proj.chevron_polygon(px, py, dx, dy), R, t)[:, 2] <= 0):
            behind += 1
    return {
        'f': fi, 'pos': (round(x, 1), round(y, 1)), 'n_anchors': len(anchors),
        'turn_m': round(nt['dist'] * 0.181, 1) if nt else None,
        'depths_m': [round(d, 2) for d in depths_m],
        'behind_cam': behind, 'clip_m': NEAR_CLIP_M,
    }


def main():
    print('init...', flush=True)
    initialize_system(); set_active_floor(FLOOR)
    loc = state.localizer
    smoother = create_smoother(lc.SMOOTHER_CONFIG['position'])
    session = _Session()
    cap = cv2.VideoCapture(VIDEO)

    reasons = collections.Counter()
    seq = []
    inliers_when_low = []
    clipped_detail = []
    # Coverage only means something while the user is actually heading for the
    # destination. floor5_2.mp4 reaches room 510 around t=88s and then wanders
    # the building, so for much of it the route points backwards - and floor
    # arrows behind the walker are correctly not drawn. Counting those frames
    # as AR failures measures the clip, not the overlay.
    by_heading = collections.defaultdict(lambda: [0, 0])

    fi = START
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    while fi <= END:
        ok, frame = cap.read()
        if not ok:
            break
        result, xy = loc.localize(frame)
        x = y = None
        heading = result.get('heading') if isinstance(result, dict) else None
        if result.get('success') and xy is not None:
            sm = smoother.update(float(xy[0]), float(xy[1]), fi / FPS,
                                 int(result.get('num_inliers', 0) or 0),
                                 measured_heading=heading)
            if len(sm) >= 2 and sm[0] is not None:
                x, y = sm[0], sm[1]

        if not result.get('success'):
            reasons['localize_failed'] += 1
            seq.append(0)
        elif x is None:
            reasons['smoother_warmup'] += 1
            seq.append(0)
        else:
            route = _sticky_route(session, FLOOR, x, y, DEST, FLOOR)
            pc = route['path_coords'] if route else []
            n_inl = int(result.get('num_inliers', 0) or 0)
            payload, why = build_ar_world_debug(
                loc, FLOOR, result.get('pose'), x, y, pc, n_inl,
                image_size=(frame.shape[1], frame.shape[0]),
                reproj_error=result.get('median_reproj_error'))
            reasons[why] += 1
            seq.append(1 if payload else 0)
            if why == 'low_inliers':
                inliers_when_low.append(n_inl)
            if why == 'all_near_clipped':
                clipped_detail.append(_why_clipped(loc, result, x, y, pc, fi))
            bucket = _route_bucket(loc, result, x, y, pc)
            by_heading[bucket][0] += 1
            by_heading[bucket][1] += 1 if payload else 0
        fi += STEP
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    cap.release()

    total = len(seq)
    shown = sum(seq)
    print(f'\nframes analysed : {total}')
    print(f'AR shown        : {shown} ({100*shown/max(1,total):.0f}%)')
    print(f'AR missing      : {total-shown} ({100*(total-shown)/max(1,total):.0f}%)')

    print('\nreason for every frame:')
    for why, n in reasons.most_common():
        print(f'  {why:18s} {n:4d}  ({100*n/max(1,total):4.0f}%)')

    if inliers_when_low:
        a = np.array(inliers_when_low)
        print(f'\ninliers on low_inliers frames: min={a.min()} median={int(np.median(a))} '
              f'max={a.max()}  (gate is {MIN_INLIERS})')

    if clipped_detail:
        print('\nall_near_clipped frames in detail (clip is %.1f m):' % clipped_detail[0]['clip_m'])
        for d in clipped_detail[:14]:
            print(f"  f{d['f']} pos={d['pos']} anchors={d['n_anchors']} "
                  f"turn={d['turn_m']}m behind_cam={d['behind_cam']} depths_m={d['depths_m']}")

    print('\ncoverage split by where the route actually is:')
    for k in ('route_ahead', 'route_side', 'route_behind', 'no_route'):
        tot, got = by_heading.get(k, [0, 0])
        if tot:
            print(f'  {k:13s} {got:3d}/{tot:<3d} ({100*got//tot:3d}%)')
    ahead_tot, ahead_got = by_heading.get('route_ahead', [0, 0])
    if ahead_tot:
        print(f'\n  >> while actually navigating toward the destination: '
              f'{100*ahead_got/ahead_tot:.0f}%')

    # Per-segment coverage: a single overall number hides that some stretches
    # of the route work well and others barely at all.
    print('\ncoverage along the walk:')
    seg = max(1, len(seq) // 8)
    for i in range(0, len(seq), seg):
        chunk = seq[i:i + seg]
        t0 = (START + i * STEP) / FPS
        t1 = (START + (i + len(chunk) - 1) * STEP) / FPS
        got = sum(chunk)
        bar = '#' * int(20 * got / len(chunk))
        print(f'  t{t0:6.0f}-{t1:<6.0f}s  {got:3d}/{len(chunk):<3d} ({100*got//len(chunk):3d}%) {bar}')

    # gap runs: consecutive missing frames
    runs, cur = [], 0
    for v in seq:
        if v == 0:
            cur += 1
        elif cur:
            runs.append(cur); cur = 0
    if cur:
        runs.append(cur)
    if runs:
        r = np.array(runs)
        secs = STEP / FPS
        print(f'\ngaps: {len(runs)} of them, longest {r.max()} frames '
              f'({r.max()*secs:.1f}s), median {int(np.median(r))} ({np.median(r)*secs:.1f}s)')
        print(f'  gaps >= 3 frames (visible dropout): {(r>=3).sum()}')
    print('\nDONE')


if __name__ == '__main__':
    main()

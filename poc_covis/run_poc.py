"""POC runner: compare BASELINE vs ENHANCED (spatial-gated) localization on the
same video, with no ground truth, using proxy metrics that expose the "wrong
far match" problem:

  success%     : fraction of sampled frames that localized
  inliers(med) : median PnP inliers (higher = stronger match)
  reproj(med)  : median reprojection error (lower = better)
  teleport%    : fraction of consecutive fixes that jumped > JUMP px in one step
                 (a jump that fast = almost certainly a wrong far match / the
                  poses that made the AR explode)
  step(med)    : median position step between fixes (smoothness)

Run from navigate_indoor/:   py poc_covis/run_poc.py
Switch back to current version: just don't run this / uninstall is automatic.
"""
import sys, os, math, cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.floor_service import initialize_system, set_active_floor
from services.state import state
from core.smoothing import create_smoother
from poc_covis import enhanced_retrieval as poc

VIDEO = 'D:/Shared/floor5_2.mp4'
FLOOR = 'floor5'
STEP = 90
JUMP = 90.0          # px in one ~1.5s step = teleport
GATE_RADIUS = 130.0


def run(mode, loc_ref):
    if mode == 'enhanced':
        poc.install(loc_ref, radius=GATE_RADIUS)
    cap = cv2.VideoCapture(VIDEO)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    succ = 0; total = 0; inliers = []; reproj = []; steps = []; teleports = 0; fixes = 0
    hjumps = []; hbig = 0
    last_xy = None; last_h = None
    fi = 0
    while fi < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read()
        if not ok:
            break
        total += 1
        res, xy = loc_ref.localize(fr)
        if res.get('success') and xy is not None:
            succ += 1
            inliers.append(int(res.get('num_inliers', 0) or 0))
            rp = res.get('median_reproj_error')
            if rp is not None:
                reproj.append(float(rp))
            x, y = float(xy[0]), float(xy[1])
            if last_xy is not None:
                st = math.hypot(x - last_xy[0], y - last_xy[1])
                steps.append(st); fixes += 1
                if st > JUMP:
                    teleports += 1
            last_xy = (x, y)
            # heading stability (orientation is the suspected AR bottleneck)
            pose = res.get('pose') or {}
            th = pose.get('theta')
            if th is not None:
                th = float(th)
                if last_h is not None:
                    hj = abs(((th - last_h + 180.0) % 360.0) - 180.0)
                    hjumps.append(hj)
                    if hj > 25.0:
                        hbig += 1
                last_h = th
            if mode == 'enhanced':
                poc.set_last_position((x, y))
        fi += STEP
    cap.release()
    if mode == 'enhanced':
        poc.uninstall()
    med = lambda a: (float(np.median(a)) if a else float('nan'))
    return {
        'mode': mode, 'total': total, 'success': succ,
        'succ_pct': 100.0 * succ / max(total, 1),
        'inliers_med': med(inliers), 'reproj_med': med(reproj),
        'teleport_pct': 100.0 * teleports / max(fixes, 1), 'teleports': teleports, 'fixes': fixes,
        'step_med': med(steps),
        'hjump_med': med(hjumps), 'hbig_pct': 100.0 * hbig / max(len(hjumps), 1), 'hbig': hbig, 'hn': len(hjumps),
    }


def main():
    print('init...', flush=True)
    initialize_system(); set_active_floor(FLOOR)
    loc_ref = state.localizer
    results = []
    for mode in ('baseline', 'enhanced'):
        print(f'\n=== running {mode} ===', flush=True)
        results.append(run(mode, loc_ref))
    print('\n' + '=' * 78)
    print(f"{'mode':<10}{'succ%':>8}{'teleport%':>11}{'step_med':>10}{'head_jump_med':>15}{'head>25deg%':>13}")
    for r in results:
        print(f"{r['mode']:<10}{r['succ_pct']:>8.1f}{r['teleport_pct']:>11.1f}{r['step_med']:>10.1f}"
              f"{r['hjump_med']:>15.1f}{r['hbig_pct']:>13.1f}")
    print('=' * 78)
    b, e = results
    print(f"\nPOSITION teleports: baseline {b['teleports']}/{b['fixes']}  ->  enhanced {e['teleports']}/{e['fixes']}")
    print(f"HEADING jumps >25deg: baseline {b['hbig']}/{b['hn']} ({b['hbig_pct']:.0f}%)  "
          f"->  enhanced {e['hbig']}/{e['hn']} ({e['hbig_pct']:.0f}%)")
    print(f"median heading jump between fixes: baseline {b['hjump_med']:.1f}deg  enhanced {e['hjump_med']:.1f}deg")


if __name__ == '__main__':
    main()

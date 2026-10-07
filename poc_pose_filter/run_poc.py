"""POC runner: localize floor5_2 once (raw stream), then compare RAW vs FILTERED
pose metrics — does the outlier-rejecting filter remove the ~6% heading jumps
without over-smoothing real motion?

Run from navigate_indoor/:  py poc_pose_filter/run_poc.py
Nothing in core/services is modified. Current version = just don't run this.
"""
import sys, os, math, cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.floor_service import initialize_system, set_active_floor
from services.state import state
from poc_pose_filter.pose_filter import PoseFilter

VIDEO = 'D:/Shared/floor5_2.mp4'
FLOOR = 'floor5'
STEP = 90
POS_JUMP = 90.0
HEAD_JUMP = 25.0


def metrics(seq):
    """seq: list of (x,y,h). Returns jump stats between consecutive poses."""
    pj, hj = [], []
    for a, b in zip(seq, seq[1:]):
        pj.append(math.hypot(b[0] - a[0], b[1] - a[1]))
        hj.append(abs(((b[2] - a[2] + 180.0) % 360.0) - 180.0))
    med = lambda v: float(np.median(v)) if v else float('nan')
    return {
        'n': len(seq),
        'pos_med': med(pj), 'pos_big': sum(1 for v in pj if v > POS_JUMP), 'pos_big_pct': 100.0 * sum(1 for v in pj if v > POS_JUMP) / max(len(pj), 1),
        'head_med': med(hj), 'head_big': sum(1 for v in hj if v > HEAD_JUMP), 'head_big_pct': 100.0 * sum(1 for v in hj if v > HEAD_JUMP) / max(len(hj), 1),
        'path_len': float(sum(pj)),
    }


def main():
    print('init...', flush=True)
    initialize_system(); set_active_floor(FLOOR)
    loc = state.localizer
    cap = cv2.VideoCapture(VIDEO); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    raw = []
    fi = 0
    while fi < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read()
        if not ok:
            break
        res, xy = loc.localize(fr)
        if res.get('success') and xy is not None:
            pose = res.get('pose') or {}
            th = pose.get('theta')
            if th is not None:
                raw.append((float(xy[0]), float(xy[1]), float(th), int(res.get('num_inliers', 0) or 0)))
        fi += STEP
    cap.release()

    raw_seq = [(x, y, h) for (x, y, h, _) in raw]

    pf = PoseFilter()
    filt_seq = []
    for (x, y, h, inl) in raw:
        fx, fy, fh, acc = pf.update(x, y, h, inl)
        filt_seq.append((fx, fy, fh))

    # Motion heading: derive orientation from the direction of travel (stable
    # position deltas) instead of the noisy PnP yaw — only when actually moving.
    MIN_MOVE = 4.0
    mh_jumps = []
    prev_mh = None
    for a, b in zip(filt_seq, filt_seq[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        if math.hypot(dx, dy) < MIN_MOVE:
            continue
        mh = math.degrees(math.atan2(dy, dx))
        if prev_mh is not None:
            mh_jumps.append(abs(((mh - prev_mh + 180.0) % 360.0) - 180.0))
        prev_mh = mh
    mh_big = sum(1 for v in mh_jumps if v > HEAD_JUMP)
    mh_med = float(np.median(mh_jumps)) if mh_jumps else float('nan')

    mr, mf = metrics(raw_seq), metrics(filt_seq)
    print('\n' + '=' * 82)
    print(f"{'stream':<10}{'frames':>8}{'pos_jump_med':>14}{'pos>90px':>12}{'head_jump_med':>15}{'head>25deg':>13}")
    for tag, m in (('RAW', mr), ('FILTERED', mf)):
        pbig = f"{m['pos_big']} ({m['pos_big_pct']:.0f}%)"
        hbig = f"{m['head_big']} ({m['head_big_pct']:.0f}%)"
        print(f"{tag:<10}{m['n']:>8}{m['pos_med']:>14.1f}{pbig:>12}{m['head_med']:>15.1f}{hbig:>13}")
    print('=' * 82)
    print(f"\nHEADING SOURCE comparison (>25deg outlier rate is what matters for AR):")
    print(f"  PnP yaw (raw)      : {mr['head_big']}/{mr['n']-1} ({mr['head_big_pct']:.0f}%)  median {mr['head_med']:.1f}deg")
    print(f"  PnP yaw (filtered) : {mf['head_big']}/{mf['n']-1} ({mf['head_big_pct']:.0f}%)  median {mf['head_med']:.1f}deg")
    _mhpct = 100.0 * mh_big / max(len(mh_jumps), 1)
    print(f"  MOTION heading     : {mh_big}/{len(mh_jumps)} ({_mhpct:.0f}%)  median {mh_med:.1f}deg   <-- from travel direction")
    print(f"POSITION teleports >90px: RAW {mr['pos_big']} ({mr['pos_big_pct']:.0f}%)  ->  FILTERED {mf['pos_big']} ({mf['pos_big_pct']:.0f}%)")
    print(f"trajectory length (should stay similar, not collapse): RAW {mr['path_len']:.0f}px  FILTERED {mf['path_len']:.0f}px")
    print(f"filter rejected {pf.n_reject}/{pf.n_reject + pf.n_accept} frames "
          f"({100.0 * pf.n_reject / max(pf.n_reject + pf.n_accept, 1):.0f}%) as outliers")


if __name__ == '__main__':
    main()

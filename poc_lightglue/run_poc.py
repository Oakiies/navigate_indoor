"""POC benchmark: SuperGlue (current) vs LightGlue (torch fp16) on one floor.

Injects LightGlueMatcher into the existing SuperPoint comparison localizer at
runtime — no core changes, reuses the existing SuperPoint keyframe DB.

Run from navigate_indoor/:  py poc_lightglue/run_poc.py [floor2]
"""
import sys, os, time, contextlib
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.floor_service import initialize_system, set_active_floor
from services.localizer_service import get_or_create_comparison_localizer
import localization_config as lc
from poc_lightglue.lightglue_matcher import LightGlueMatcher

FLOOR = sys.argv[1] if len(sys.argv) > 1 else 'floor2'
VIDEO = {'floor2': 'uploads/floor2_1.mov', 'floor3': 'uploads/floor3_6.mov',
         'floor5': 'uploads/floor5_2.mp4'}.get(FLOOR, 'uploads/floor2_1.mov')
N_FRAMES = 20


def sample(video, n):
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = int(1.5 * fps); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []; fi = 0
    while fi < total and len(frames) < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read()
        if not ok: break
        frames.append(fr); fi += step
    cap.release(); return frames


def run(loc, frames):
    ts = []; res_xy = []
    for fr in frames:
        with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
            t = time.time(); res, xy = loc.localize(fr); ts.append(time.time() - t)
        res_xy.append((bool(res.get('success')), xy, int(res.get('num_inliers', 0) or 0)))
    return ts, res_xy


def summarize(name, ts, rx, tk):
    succ = sum(1 for s, _, _ in rx if s)
    inl = [i for s, _, i in rx if s]
    print(f"  {name:26s} top_k={tk:<2}  time_med={1000*np.median(ts):6.0f}ms  "
          f"succ={succ}/{len(rx)}  inliers_med={np.median(inl) if inl else 0:.0f}")
    return rx


def agree(a, b):
    ds = []
    for (sa, xa, _), (sb, xb, _) in zip(a, b):
        if sa and sb and xa is not None and xb is not None:
            ds.append(float(np.hypot(xa[0] - xb[0], xa[1] - xb[1])))
    return ds


def main():
    print(f"init... floor={FLOOR} video={VIDEO}", flush=True)
    with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
        initialize_system(); set_active_floor(FLOOR)
        loc = get_or_create_comparison_localizer(FLOOR)
        frames = sample(VIDEO, N_FRAMES)
    print(f"sampled {len(frames)} frames\n")

    baseline_matcher = loc.superglue_matcher   # SuperGlue
    lg = LightGlueMatcher(mp=True, flash=True)  # LightGlue fp16 + adaptive

    print("=== SuperGlue (current) ===")
    sg_rx = {}
    for tk in (10, 4):
        lc.LOCALIZATION_PARAMS['top_k'] = tk
        loc.superglue_matcher = baseline_matcher
        ts, rx = run(loc, frames); sg_rx[tk] = summarize("SuperGlue", ts, rx, tk)

    print("\n=== LightGlue (torch, fp16+flash+adaptive) ===")
    lg_rx = {}
    for tk in (10, 4):
        lc.LOCALIZATION_PARAMS['top_k'] = tk
        loc.superglue_matcher = lg
        ts, rx = run(loc, frames); lg_rx[tk] = summarize("LightGlue", ts, rx, tk)

    print("\n=== agreement (median position gap, px, on commonly-successful frames) ===")
    for tk in (10, 4):
        d = agree(sg_rx[tk], lg_rx[tk])
        print(f"  top_k={tk}: median_gap={np.median(d) if d else float('nan'):.1f}px  (n={len(d)})")


if __name__ == '__main__':
    main()

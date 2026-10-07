"""Benchmark the WINNING stack (ONNX-MegaLoc io-binding + GPU-preprocess +
LightGlue) vs the current stack (torch-MegaLoc + SuperGlue), on any floor.

Reports speed (frame median / total), success rate, trajectory stability
(teleport jumps), and position agreement with the current localizer.

Run from navigate_indoor/:  py poc_full_pipeline/bench_winning.py [floor5]
"""
import sys, os, time, math, contextlib
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.floor_service import initialize_system, set_active_floor
from services.localizer_service import get_or_create_comparison_localizer
import localization_config as lc
from poc_lightglue.lightglue_matcher import LightGlueMatcher
from poc_megaloc_onnx.onnx_megaloc import OnnxMegaLoc
import poc_megaloc_onnx.gpu_preprocess as gp

FLOOR = sys.argv[1] if len(sys.argv) > 1 else 'floor5'
CANDS = {'floor5': ['uploads/floor5_2.mp4', 'D:/Shared/floor5_2.mp4'],
         'floor2': ['uploads/floor2_1.mov', 'D:/Shared/floor2_1.mov'],
         'floor3': ['uploads/floor3_6.mov', 'D:/Shared/floor3_2.mov'],
         'floor4': ['D:/Shared/floor4_2.mov', 'D:/Shared/floor4_1.mov']}
VIDEO = next((p for p in CANDS.get(FLOOR, []) if os.path.exists(p)), None)
MEGA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'poc_megaloc_onnx', 'megaloc_fp16.onnx')
POS_JUMP = 90.0


def sample(video, n=30):
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = int(1.5 * fps); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []; fi = 0
    while fi < total and len(out) < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read()
        if not ok: break
        out.append(fr); fi += step
    cap.release(); return out


def run(loc, frames):
    ts, out = [], []
    for fr in frames:
        with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
            t = time.time(); res, xy = loc.localize(fr); ts.append(time.time() - t)
        out.append((bool(res.get('success')), xy, int(res.get('num_inliers', 0) or 0)))
    return ts, out


def teleports(seq):
    xs = [xy for s, xy, _ in seq if s and xy is not None]
    return sum(1 for a, b in zip(xs, xs[1:]) if math.hypot(b[0]-a[0], b[1]-a[1]) > POS_JUMP)


def summarize(tag, ts, out):
    succ = sum(1 for s, _, _ in out if s)
    inl = [i for s, _, i in out if s]
    print(f"  {tag:40s} frame_med={1000*np.median(ts):6.0f}ms  total={sum(ts):5.2f}s  "
          f"succ={succ}/{len(out)}  inliers_med={np.median(inl) if inl else 0:.0f}  teleports={teleports(out)}")
    return out


def main():
    if VIDEO is None:
        print(f"no video found for {FLOOR}"); return
    print(f"init... floor={FLOOR} video={VIDEO}", flush=True)
    with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
        initialize_system(); set_active_floor(FLOOR)
        loc = get_or_create_comparison_localizer(FLOOR)
        frames = sample(VIDEO)
    print(f"matching_mode={loc.matching_mode}  sampled={len(frames)} frames\n")
    if loc.matching_mode != 'superpoint':
        print(f"WARNING: {FLOOR} has no SuperPoint map (matching_mode={loc.matching_mode}); "
              f"LightGlue needs SuperPoint features. Aborting.")
        return

    torch_mega, superglue = loc.retrieval_model, loc.superglue_matcher

    print("=== CURRENT: torch-MegaLoc + SuperGlue (top_k=10) ===")
    gp.unpatch()
    loc.retrieval_model, loc.superglue_matcher = torch_mega, superglue
    lc.LOCALIZATION_PARAMS['top_k'] = 10
    base = summarize("current", *run(loc, frames))

    print("\n=== WINNING: ONNX-MegaLoc + GPU-preprocess + LightGlue ===")
    loc.retrieval_model = OnnxMegaLoc(MEGA)
    loc.superglue_matcher = LightGlueMatcher(mp=True, flash=True)
    gp.patch()
    for tk in (10, 4):
        lc.LOCALIZATION_PARAMS['top_k'] = tk
        opt = summarize(f"winning (top_k={tk})", *run(loc, frames))
        if tk == 4:
            d = [math.hypot(xa[0]-xb[0], xa[1]-xb[1])
                 for (sa, xa, _), (sb, xb, _) in zip(base, opt)
                 if sa and sb and xa is not None and xb is not None]
            print(f"\n  position gap vs current: median={np.median(d) if d else float('nan'):.2f}px  "
                  f"max={max(d) if d else float('nan'):.1f}px  (n={len(d)})")


if __name__ == '__main__':
    main()

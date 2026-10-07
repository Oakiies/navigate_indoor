"""Full-pipeline POC: MegaLoc-ONNX(fp16) + SuperPoint + LightGlue  vs  current
(torch MegaLoc + SuperPoint + SuperGlue). Measures the whole loc.localize() wall
time per frame. No core files modified — both optimized components are injected
into an existing comparison localizer at runtime.

Run from navigate_indoor/:  py poc_full_pipeline/run_poc.py [floor2]
"""
import sys, os, time, contextlib
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.floor_service import initialize_system, set_active_floor
from services.localizer_service import get_or_create_comparison_localizer
import localization_config as lc
from poc_lightglue.lightglue_matcher import LightGlueMatcher
from poc_megaloc_onnx.onnx_megaloc import OnnxMegaLoc

FLOOR = sys.argv[1] if len(sys.argv) > 1 else 'floor2'
VIDEO = {'floor2': 'uploads/floor2_1.mov', 'floor3': 'uploads/floor3_6.mov',
         'floor5': 'uploads/floor5_2.mp4'}.get(FLOOR, 'uploads/floor2_1.mov')
ONNX_FP16 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'poc_megaloc_onnx', 'megaloc_fp16.onnx')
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
    ts, out = [], []
    for fr in frames:
        with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
            t = time.time(); res, xy = loc.localize(fr); ts.append(time.time() - t)
        out.append((bool(res.get('success')), xy, int(res.get('num_inliers', 0) or 0)))
    return ts, out


def report(name, ts, out, tk):
    succ = sum(1 for s, _, _ in out if s)
    inl = [i for s, _, i in out if s]
    tot = sum(ts)
    print(f"  {name:34s} top_k={tk:<2}  frame_med={1000*np.median(ts):6.0f}ms  "
          f"20-frame_total={tot:5.2f}s  succ={succ}/{len(out)}  inliers_med={np.median(inl) if inl else 0:.0f}")
    return out


def gap(a, b):
    d = [float(np.hypot(xa[0]-xb[0], xa[1]-xb[1]))
         for (sa, xa, _), (sb, xb, _) in zip(a, b) if sa and sb and xa is not None and xb is not None]
    return d


def main():
    print(f"init... floor={FLOOR}", flush=True)
    with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
        initialize_system(); set_active_floor(FLOOR)
        loc = get_or_create_comparison_localizer(FLOOR)
        frames = sample(VIDEO, N_FRAMES)
    print(f"sampled {len(frames)} frames\n")

    torch_megaloc = loc.retrieval_model
    superglue = loc.superglue_matcher
    lg = LightGlueMatcher(mp=True, flash=True)
    onnx_megaloc = OnnxMegaLoc(ONNX_FP16)

    print("=== CURRENT: torch-MegaLoc + SuperPoint + SuperGlue ===")
    lc.LOCALIZATION_PARAMS['top_k'] = 10
    loc.retrieval_model = torch_megaloc; loc.superglue_matcher = superglue
    base = report("current (SG, top_k10)", *run(loc, frames), 10)

    print("\n=== POC: ONNX-MegaLoc + SuperPoint + LightGlue ===")
    loc.retrieval_model = onnx_megaloc; loc.superglue_matcher = lg
    for tk in (10, 4):
        lc.LOCALIZATION_PARAMS['top_k'] = tk
        tag = f"ONNX-MegaLoc + LightGlue"
        opt = report(tag, *run(loc, frames), tk)
        if tk == 4:
            d = gap(base, opt)
            print(f"     position gap vs current: median={np.median(d) if d else float('nan'):.1f}px (n={len(d)})")


if __name__ == '__main__':
    main()

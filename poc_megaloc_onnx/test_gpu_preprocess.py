"""Measure GPU-side MegaLoc preprocessing vs the stock PIL/CPU path.
Config: ONNX-MegaLoc (io-binding) + torch SuperPoint + LightGlue, top_k=4.

Run from navigate_indoor/:  py poc_megaloc_onnx/test_gpu_preprocess.py [floor2]
"""
import sys, os, time, contextlib
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.floor_service import initialize_system, set_active_floor
from services.localizer_service import get_or_create_comparison_localizer
import localization_config as lc
from poc_lightglue.lightglue_matcher import LightGlueMatcher
from poc_megaloc_onnx.onnx_megaloc import OnnxMegaLoc
import poc_megaloc_onnx.gpu_preprocess as gp

FLOOR = sys.argv[1] if len(sys.argv) > 1 else 'floor2'
VIDEO = 'uploads/floor2_1.mov'
MEGA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'poc_megaloc_onnx', 'megaloc_fp16.onnx')


def sample(video, n=20):
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = int(1.5 * fps); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []; fi = 0
    while fi < total and len(out) < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read()
        if not ok: break
        out.append(fr); fi += step
    cap.release(); return out


def run(loc, frames):
    gdt, wall, out = [], [], []
    for fr in frames:
        with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
            t = time.time(); res, xy = loc.localize(fr); wall.append(time.time() - t)
        gdt.append((res.get('timing') or {}).get('global_descriptor', 0.0))
        out.append((bool(res.get('success')), xy))
    m = lambda v: float(np.median(v)) if v else 0.0
    succ = sum(1 for s, _ in out if s)
    return 1000 * m(gdt), 1000 * m(wall), succ, out


def gap(a, b):
    return [float(np.hypot(xa[0]-xb[0], xa[1]-xb[1]))
            for (sa, xa), (sb, xb) in zip(a, b)
            if sa and sb and xa is not None and xb is not None]


def main():
    with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
        initialize_system(); set_active_floor(FLOOR)
        loc = get_or_create_comparison_localizer(FLOOR)
        frames = sample(VIDEO)
    loc.retrieval_model = OnnxMegaLoc(MEGA)
    loc.superglue_matcher = LightGlueMatcher(mp=True, flash=True)
    lc.LOCALIZATION_PARAMS['top_k'] = 4
    print(f"floor={FLOOR} frames={len(frames)}\n")

    gp.unpatch()
    gd1, w1, s1, o1 = run(loc, frames)
    print(f"  PIL/CPU preprocess   global_desc={gd1:5.1f}ms  localize={w1:6.1f}ms  succ={s1}/{len(frames)}")

    gp.patch()
    gd2, w2, s2, o2 = run(loc, frames)
    print(f"  GPU preprocess       global_desc={gd2:5.1f}ms  localize={w2:6.1f}ms  succ={s2}/{len(frames)}")

    d = gap(o1, o2)
    print(f"\n  global_desc saved: {gd1-gd2:.1f}ms   localize saved: {w1-w2:.1f}ms")
    print(f"  position gap PIL vs GPU preprocess: median={np.median(d) if d else float('nan'):.2f}px (n={len(d)})")


if __name__ == '__main__':
    main()

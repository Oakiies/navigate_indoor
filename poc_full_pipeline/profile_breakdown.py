"""Profile the optimized pipeline (ONNX-MegaLoc + SuperPoint + LightGlue, top_k=4)
to see where the remaining ~174ms/frame goes. Reads result['timing'] buckets.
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
VIDEO = 'uploads/floor2_1.mov'
ONNX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'poc_megaloc_onnx', 'megaloc_fp16.onnx')


def sample(video, n=20):
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = int(1.5 * fps); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fr_list = []; fi = 0
    while fi < total and len(fr_list) < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read()
        if not ok: break
        fr_list.append(fr); fi += step
    cap.release(); return fr_list


def main():
    with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
        initialize_system(); set_active_floor(FLOOR)
        loc = get_or_create_comparison_localizer(FLOOR)
        frames = sample(VIDEO)
    loc.retrieval_model = OnnxMegaLoc(ONNX)
    loc.superglue_matcher = LightGlueMatcher(mp=True, flash=True)
    lc.LOCALIZATION_PARAMS['top_k'] = 4

    keys = ['global_descriptor', 'pca', 'retrieval_initial', 'feature_extract',
            'matching', 'pnp', 'candidate_count', 'total']
    acc = {k: [] for k in keys}; wall = []; nkp = []
    for fr in frames:
        with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
            t = time.time(); res, xy = loc.localize(fr); wall.append(time.time() - t)
        tm = res.get('timing') or {}
        for k in keys:
            acc[k].append(tm.get(k, 0.0))
        di = res.get('debug_info') or {}
        qk = di.get('query_keypoints')
        if qk is not None:
            nkp.append(len(qk))
        elif res.get('num_matches'):
            nkp.append(res.get('num_matches'))
    med = lambda v: float(np.median(v)) if v else 0.0
    print(f"\n=== optimized pipeline breakdown (floor2, median/frame, top_k=4) ===")
    for k in keys:
        unit = '' if k == 'candidate_count' else ' ms'
        val = med(acc[k]) if k == 'candidate_count' else 1000 * med(acc[k])
        print(f"  {k:20s} {val:8.1f}{unit}")
    print(f"  {'WALL(localize)':20s} {1000*med(wall):8.1f} ms")
    if nkp:
        print(f"  query keypoints med  {med(nkp):8.0f}")


if __name__ == '__main__':
    main()

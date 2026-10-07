"""Find the best image FORMAT and RESOLUTION for sending query frames to the server.

The frontend captures a frame, encodes it (format + quality), and POSTs it; the
server decodes and localizes. The server ALWAYS resizes the query back to the
camera reference size (cx*2 x cy*2) before feature extraction
(core.localization.resize_query_image), so a smaller / more-compressed upload
loses detail that the extractor then works on upscaled — a real accuracy hit.

This sweep encodes each sampled frame under a set of (format, quality, scale)
options, measures the ENCODED SIZE, then decodes and runs the FULL real pipeline
(localizer.localize) so retrieval + matching + PnP all see the degraded image.
Reports accuracy (pose success, median PnP inliers) vs the lossless full-res
baseline, next to bytes-on-the-wire — so you can pick the smallest upload that
keeps accuracy.

Two axes are swept independently to isolate each variable:
  1. FORMAT  at full resolution
  2. RESOLUTION at a fixed good format (default jpg q85)

Run from navigate_indoor/:
    py poc_image_transport/sweep_image.py floor2 --n 20
    py poc_image_transport/sweep_image.py floor5 --res-format jpg:80
"""
import sys, os, time, contextlib, argparse
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.floor_service import initialize_system, set_active_floor
from services.localizer_service import get_or_create_comparison_localizer
import localization_config as lc

VIDEOS = {'floor2': 'uploads/floor2_1.mov', 'floor3': 'uploads/floor3_6.mov',
          'floor5': 'uploads/floor5_2.mp4'}

# format sweep at full resolution: (label, ext, imencode param)
FORMAT_OPTS = [
    ('png',      '.png',  [cv2.IMWRITE_PNG_COMPRESSION, 3]),
    ('jpg q95',  '.jpg',  [cv2.IMWRITE_JPEG_QUALITY, 95]),
    ('jpg q85',  '.jpg',  [cv2.IMWRITE_JPEG_QUALITY, 85]),
    ('jpg q75',  '.jpg',  [cv2.IMWRITE_JPEG_QUALITY, 75]),
    ('jpg q60',  '.jpg',  [cv2.IMWRITE_JPEG_QUALITY, 60]),
    ('webp q90', '.webp', [cv2.IMWRITE_WEBP_QUALITY, 90]),
    ('webp q80', '.webp', [cv2.IMWRITE_WEBP_QUALITY, 80]),
]
RES_SCALES = [1.0, 0.75, 0.5, 0.4, 0.3]


def sample_frames(video, n):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = int(1.5 * fps)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames, fi = [], 0
    while fi < total and len(frames) < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr); fi += step
    cap.release()
    return frames


def encode_decode(frame, ext, param, scale):
    """Downscale -> encode (measure bytes) -> decode back to BGR array."""
    if scale != 1.0:
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    t = time.time()
    ok, buf = cv2.imencode(ext, frame, param)
    enc_ms = (time.time() - t) * 1000
    if not ok:
        return None, 0, 0.0
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return dec, len(buf), enc_ms


def run_combo(loc_obj, frames, ext, param, scale):
    sizes, succ, inliers = [], [], []
    for fr in frames:
        dec, nbytes, _ = encode_decode(fr, ext, param, scale)
        if dec is None:
            continue
        with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
            result, _ = loc_obj.localize(dec)
        sizes.append(nbytes)
        ok = bool(result.get('success'))
        succ.append(ok)
        inliers.append(int(result.get('num_inliers', 0) or 0))
    return sizes, succ, inliers


def fmt_row(label, dims, sizes, succ, inliers, base_kb=None):
    kb = np.median(sizes) / 1024.0 if sizes else 0.0
    s = sum(succ)
    inl_ok = [i for i, o in zip(inliers, succ) if o]
    inl = np.median(inl_ok) if inl_ok else 0
    rel = f"{kb/base_kb*100:4.0f}%" if base_kb else "  -- "
    print(f"  {label:<10}{dims:>11}{kb:>9.0f} KB{rel:>7}   success={s:>2}/{len(succ)}  inliers_med={inl:>3.0f}")
    return kb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('floor', nargs='?', default='floor2')
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--top-k', type=int, default=10)
    ap.add_argument('--res-format', default='jpg:85',
                    help='format for the resolution sweep, e.g. jpg:85 or webp:80')
    args = ap.parse_args()

    video = VIDEOS.get(args.floor, VIDEOS['floor2'])
    print(f"init... floor={args.floor} video={video} top_k={args.top_k}", flush=True)
    with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
        initialize_system(); set_active_floor(args.floor)
        loc_obj = get_or_create_comparison_localizer(args.floor)
        from poc_lightglue.lightglue_matcher import LightGlueMatcher
        loc_obj.superglue_matcher = LightGlueMatcher(mp=True, flash=True)  # recommended matcher
        lc.LOCALIZATION_PARAMS['top_k'] = args.top_k
        frames = sample_frames(video, args.n)
    if not frames:
        print("No frames sampled."); return
    fh, fw = frames[0].shape[:2]
    print(f"sampled {len(frames)} frames @ source {fw}x{fh}  (server resizes to reference before extract)\n")

    print("=== Sweep 1: FORMAT at full resolution ===")
    print(f"  {'format':<10}{'dims':>11}{'size':>12}{'rel':>7}   accuracy")
    base_kb = None
    for label, ext, param in FORMAT_OPTS:
        sizes, succ, inliers = run_combo(loc_obj, frames, ext, param, 1.0)
        kb = fmt_row(label, f"{fw}x{fh}", sizes, succ, inliers, base_kb)
        if label == 'png':
            base_kb = kb  # lossless full-res baseline

    # resolution sweep at a fixed format
    rf, rq = args.res_format.split(':')
    ext = {'jpg': '.jpg', 'png': '.png', 'webp': '.webp'}[rf]
    param = {'jpg': [cv2.IMWRITE_JPEG_QUALITY, int(rq)],
             'webp': [cv2.IMWRITE_WEBP_QUALITY, int(rq)],
             'png': [cv2.IMWRITE_PNG_COMPRESSION, 3]}[rf]
    print(f"\n=== Sweep 2: RESOLUTION at {rf} q{rq} ===")
    print(f"  {'scale':<10}{'dims':>11}{'size':>12}{'rel':>7}   accuracy")
    for scale in RES_SCALES:
        sizes, succ, inliers = run_combo(loc_obj, frames, ext, param, scale)
        dims = f"{int(fw*scale)}x{int(fh*scale)}"
        fmt_row(f"{scale:.2f}x", dims, sizes, succ, inliers, base_kb)


if __name__ == '__main__':
    main()

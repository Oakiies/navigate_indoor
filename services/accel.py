"""Accelerated inference wiring (opt-in via NAV_ACCEL=1).

Applies the validated fast stack to a localizer at creation time, WITHOUT editing
the core localization code:
  * SuperGlue  -> LightGlue            (poc_lightglue)
  * torch MegaLoc -> ONNX MegaLoc fp16 (poc_megaloc_onnx, one shared session)
  * PIL/CPU preprocess -> GPU preprocess (monkey-patch extract_global_features)
  * top_k -> config.ACCEL_TOP_K

Everything is guarded/try-excepted: if any accelerated component is unavailable
(missing ONNX file, no CUDA EP, import error) the localizer keeps its original
component and logs a warning, so navigation still works.

Toggle off by unsetting NAV_ACCEL — nothing here runs and behaviour is identical
to before.
"""
import os
import threading

import config

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MEGA_ONNX = os.path.join(_ROOT, 'poc_megaloc_onnx', 'megaloc_fp16.onnx')

_lock = threading.Lock()
_global_applied = False
_shared_onnx_mega = None


def _apply_global():
    """One-time: enable GPU preprocessing and set top_k. Idempotent."""
    global _global_applied
    if _global_applied:
        return
    try:
        import poc_megaloc_onnx.gpu_preprocess as gp
        gp.patch()
        print("[ACCEL] MegaLoc GPU preprocessing enabled")
    except Exception as exc:
        print(f"[ACCEL] gpu_preprocess unavailable ({exc}); using CPU preprocess")
    try:
        import localization_config as lc
        lc.LOCALIZATION_PARAMS['top_k'] = config.ACCEL_TOP_K
        print(f"[ACCEL] top_k = {config.ACCEL_TOP_K}")
    except Exception as exc:
        print(f"[ACCEL] could not set top_k ({exc})")
    _global_applied = True


def _get_onnx_mega():
    """Shared ONNX-MegaLoc session (model is floor-independent -> one instance)."""
    global _shared_onnx_mega
    if _shared_onnx_mega is None:
        from poc_megaloc_onnx.onnx_megaloc import OnnxMegaLoc
        _shared_onnx_mega = OnnxMegaLoc(_MEGA_ONNX)
    return _shared_onnx_mega


def accelerate_localizer(loc):
    """Swap in the fast components on an already-built Localizer (idempotent)."""
    if not config.ACCEL_MODE:
        return loc
    with _lock:
        _apply_global()

        # SuperGlue -> LightGlue (needs a SuperPoint map; localizer falls back to
        # orb when none, in which case we leave matching untouched)
        if getattr(loc, 'matching_mode', None) == 'superpoint' \
                and getattr(loc, 'superglue_matcher', None) is not None:
            try:
                from poc_lightglue.lightglue_matcher import LightGlueMatcher
                if not isinstance(loc.superglue_matcher, LightGlueMatcher):
                    loc.superglue_matcher = LightGlueMatcher(mp=True, flash=True)
                    print(f"[ACCEL] {loc.floor_id}: SuperGlue -> LightGlue")
            except Exception as exc:
                print(f"[ACCEL] {loc.floor_id}: LightGlue unavailable, keeping SuperGlue ({exc})")

        # torch MegaLoc -> shared ONNX MegaLoc — ONLY if the ONNX session actually
        # runs on CUDA. On CPU it is ~476ms (SLOWER than torch on GPU ~49ms), so in
        # that case keep torch MegaLoc.
        if getattr(loc, 'retrieval_mode', None) == 'megaloc' and os.path.exists(_MEGA_ONNX):
            try:
                if loc.retrieval_model.__class__.__name__ != 'OnnxMegaLoc':
                    onnx_m = _get_onnx_mega()
                    if getattr(onnx_m, 'on_cuda', False):
                        loc.retrieval_model = onnx_m
                        loc.netvlad_model = onnx_m
                        print(f"[ACCEL] {loc.floor_id}: MegaLoc torch -> ONNX fp16")
                    else:
                        print(f"[ACCEL] {loc.floor_id}: ONNX on CPU — keeping torch MegaLoc "
                              f"(GPU, faster). Fix: onnxruntime-gpu==1.20.1 (CUDA-12).")
            except Exception as exc:
                print(f"[ACCEL] {loc.floor_id}: ONNX MegaLoc unavailable, keeping torch ({exc})")
    return loc

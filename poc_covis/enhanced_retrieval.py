"""POC: spatial-gated (traveling) localization on top of the existing retrieval.

WebARNav's "traveling localization" idea: once you know roughly where the user
is, only retrieve keyframes NEAR that position — this stops the localizer from
matching a visually-similar but far-away corridor (the wrong matches that make
the pose explode).

This module DOES NOT modify core files. It monkey-patches
`core.localization.image_retrieval` at runtime; call install()/uninstall() to
toggle. Spatial gate is applied to the global-descriptor similarity scores
BEFORE the existing co-visibility re-ranking runs.
"""
import numpy as np
from core import localization as loc

_orig_image_retrieval = None
_state = {
    'kf_xy': None,       # (N,2) floor-plan pos per keyframe (NaN if unknown)
    'last_xy': None,     # last good (x,y); None => no gate (global search)
    'radius': 130.0,     # gate radius (floor-plan px)
    'min_keep': 3,       # if fewer survive the gate, skip gating (recovery)
    'gated_frames': 0,
    'ungated_frames': 0,
}


def _precompute_kf_xy(localizer):
    db = localizer.database
    H = getattr(localizer, 'H_matrix', None)
    fc = getattr(localizer, 'floor_config', None)
    poses = db.get('poses', [])
    xy = np.full((len(poses), 2), np.nan, dtype=np.float64)
    for i, p in enumerate(poses):
        pos = p.get('position') if isinstance(p, dict) else None
        if pos is None:
            continue
        try:
            px = loc.project_to_floor_plan(np.asarray(pos, float), H, fc)
            if px is not None and np.all(np.isfinite(px)):
                xy[i] = [float(px[0]), float(px[1])]
        except Exception:
            pass
    return xy


def install(localizer, radius=130.0):
    """Enable spatial gating. Returns True on success."""
    global _orig_image_retrieval
    _state['kf_xy'] = _precompute_kf_xy(localizer)
    _state['radius'] = float(radius)
    _state['last_xy'] = None
    _state['gated_frames'] = 0
    _state['ungated_frames'] = 0
    if _orig_image_retrieval is None:
        _orig_image_retrieval = loc.image_retrieval
    loc.image_retrieval = _enhanced_retrieval
    n_known = int(np.sum(~np.isnan(_state['kf_xy'][:, 0])))
    print(f"[POC] spatial gating ON  (radius={radius}px, keyframes with known pos: {n_known}/{len(_state['kf_xy'])})")
    return True


def uninstall():
    """Restore the original retrieval (switch back to current behaviour)."""
    global _orig_image_retrieval
    if _orig_image_retrieval is not None:
        loc.image_retrieval = _orig_image_retrieval
    _state['last_xy'] = None
    print(f"[POC] spatial gating OFF (gated {_state['gated_frames']} / ungated {_state['ungated_frames']} frames)")


def set_last_position(xy):
    _state['last_xy'] = None if xy is None else (float(xy[0]), float(xy[1]))


def _enhanced_retrieval(query_desc, database, top_k=15, use_netvlad=False):
    # only gate the global-descriptor path with a known last position
    if not use_netvlad or _state['kf_xy'] is None or _state['last_xy'] is None:
        _state['ungated_frames'] += 1
        return _orig_image_retrieval(query_desc, database, top_k=top_k, use_netvlad=use_netvlad)

    db_descs = database['global_descriptors']
    sim = np.dot(db_descs, query_desc).astype(np.float64)

    lx, ly = _state['last_xy']
    kfxy = _state['kf_xy']
    d = np.hypot(kfxy[:, 0] - lx, kfxy[:, 1] - ly)
    far = (d > _state['radius']) & ~np.isnan(d)        # KNOWN-position & far → suppress
    keep = np.sum(~far)
    if keep >= _state['min_keep']:
        sim = np.where(far, -1e9, sim)
        _state['gated_frames'] += 1
    else:
        _state['ungated_frames'] += 1                 # too few near → global (recovery)

    return loc._paper_style_covisibility_rerank(sim, database, top_k=top_k)

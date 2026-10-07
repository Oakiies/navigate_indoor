"""Run the production localizer over the labelled floor5 queries and dump the
final 2D-3D correspondences (the set the accepted pose was solved from), plus
K / H / floor_config, so P4Pf can be re-solved offline with any subset size."""
import pickle, sys
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import evaluate_localization as ev
import core.localization as L

calls = []
_orig = L.solve_pnp_ransac
def spy(p2d, p3d, K, *a, **kw):
    out = _orig(p2d, p3d, K, *a, **kw)
    calls.append((np.array(p2d), np.array(p3d), out))
    return out
L.solve_pnp_ransac = spy

floor = "floor5"
import json
bcfg = json.loads((BASE / "config" / "building.json").read_text(encoding="utf-8"))
paths = ev.floor_paths(bcfg, floor)
GT_CSV = BASE.parent / "visualize" / "data" / "test-queries" / "ground_truth.csv"
gt = ev.load_ground_truth(GT_CSV, floor)
image_root = GT_CSV.parent if (GT_CSV.parent / gt[0]["image_path"]).exists() else GT_CSV.parent / f"label_{floor}"
from core.localizer import Localizer
from services.accel import accelerate_localizer
ev.preseed_onnx_megaloc()
loc = Localizer(floor_id=floor, data_dir=paths["data_dir"], floor_plan_path=paths["floor_plan_path"],
                json_map_path=paths["json_map_path"], matching_mode="superpoint", retrieval_mode="megaloc")
accelerate_localizer(loc)

rows = []
for g in gt:
    calls.clear()
    img = image_root / g["image_path"]
    if not img.exists():
        print("missing", img); continue
    res, xy = loc.localize(img)
    if not res.get("success") or xy is None:
        continue
    pos = np.asarray(res["pose"]["position"], float)
    best = None
    for p2d, p3d, (ok, R, t, inl) in calls:
        if ok and np.allclose(L.get_camera_position(R, t), pos, atol=1e-6):
            best = (p2d, p3d, inl); break
    if best is None:
        print("no matching call for", g["label_id"]); continue
    rows.append({"label_id": g["label_id"], "gt": (g["x"], g["y"]), "pred": tuple(xy),
                 "p2d": best[0], "p3d": best[1], "inliers": np.asarray(best[2]).reshape(-1)})
    print(g["label_id"], len(best[0]), "corr,", len(rows[-1]["inliers"]), "inliers")

pickle.dump({"rows": rows, "K": np.asarray(loc.K), "H": loc.H_matrix, "floor_config": loc.floor_config},
            open(Path(__file__).parent / "out" / "floor5_corr.pkl", "wb"))
print("saved", len(rows))

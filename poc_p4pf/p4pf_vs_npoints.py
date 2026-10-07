"""Camera-localization error vs number of feature points fed to P4Pf (floor5, labelled GT).

Pool = the RANSAC-inlier 2D-3D correspondences the production localizer accepted.
For each query and each N: draw N of them at random (TRIALS times), estimate pose + focal
with poselib P4Pf (200 minimal 4-subsets scored on the N points, best kept, then pose
refined on all N at that focal), project the camera centre to the floor plan with the
production H/floor_config and compare to the labelled ground truth."""
import pickle, sys
from pathlib import Path
import numpy as np, poselib
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[0]))
import core.localization as L

M_PER_PX = 0.181
NS = [4, 5, 6, 8, 10, 12, 16, 20, 30, 40, 60, 80]
TRIALS, HYP = 100, 200
d = pickle.load(open(HERE / "out" / "floor5_corr.pkl", "rb"))
K, H, FC = d["K"], d["H"], d["floor_config"]
c = K[:2, 2]
rng = np.random.default_rng(0)

def cost(pose, f, x, X):
    P = (pose.R @ X.T).T + pose.t
    if np.any(P[:, 2] <= 0): return np.inf
    e = np.linalg.norm(f * P[:, :2] / P[:, 2:3] - x, axis=1)
    return np.minimum(e, 8.0).sum()

def solve(x, X):
    n, best = len(x), (np.inf, None, None)
    for _ in range(1 if n == 4 else HYP):
        idx = rng.choice(n, 4, replace=False) if n > 4 else np.arange(4)
        try: poses, fs = poselib.p4pf(x[idx], X[idx], True)
        except Exception: continue
        for p, f in zip(poses, fs):
            cst = cost(p, f, x, X)
            if cst < best[0]: best = (cst, p, f)
    if best[1] is None: return None
    _, p, f = best
    if n > 4:
        cam = {"model": "SIMPLE_PINHOLE", "width": 1920, "height": 1080, "params": [f, 0.0, 0.0]}
        try: p = poselib.refine_absolute_pose(x, X, p, cam)[0]   # returns (pose, info)
        except Exception: pass
        except Exception: pass
    return p, f

def xy_of(p):
    return np.asarray(L.project_to_floor_plan(-p.R.T @ p.t, H, FC), float)

gt_err = {n: [] for n in NS}; dev = {n: [] for n in NS}; gq = {n: [] for n in NS}; vq = {n: [] for n in NS}; foc = {n: [] for n in NS}; nq = {n: 0 for n in NS}
for r in d["rows"]:
    pool2, pool3 = r["p2d"][r["inliers"]].astype(float) - c, r["p3d"][r["inliers"]].astype(float)
    gt, pred = np.array(r["gt"]), np.array(r["pred"])
    for n in NS:
        if len(pool2) < n: continue
        nq[n] += 1
        g_l, v_l = [], []
        for _ in range(TRIALS if n < 30 else 40):
            i = rng.choice(len(pool2), n, replace=False)
            s_ = solve(pool2[i], pool3[i])
            if s_:
                xy = xy_of(s_[0])
                gt_err[n].append(np.hypot(*(xy - gt)) * M_PER_PX)
                dev[n].append(np.hypot(*(xy - pred)) * M_PER_PX)
                g_l.append(gt_err[n][-1]); v_l.append(dev[n][-1])
                foc[n].append(s_[1])
        if g_l: gq[n].append(np.mean(g_l)); vq[n].append(np.mean(v_l))
ref = np.array([np.hypot(*(np.array(r["pred"]) - np.array(r["gt"]))) * M_PER_PX for r in d["rows"]])
print("pipeline (P3P, known K) vs GT: mean %.2f m" % ref.mean())
S = {}
for n in NS:
    g, v = np.array(gq[n]), np.array(vq[n])       # per-query mean over trials -> mean/SEM across queries
    sg, sv = g.std(ddof=1) / np.sqrt(len(g)), v.std(ddof=1) / np.sqrt(len(v))
    S[n] = dict(g=(g.mean() - sg, g.mean(), g.mean() + sg), v=(v.mean() - sv, v.mean(), v.mean() + sv, np.percentile(dev[n], 90)),
                n=nq[n], f=np.median(foc[n]))
    print(f"N={n:3d} queries={nq[n]:2d} | err vs GT mean={S[n]['g'][1]:.2f}+-{sg:.2f} | dev vs localized mean={S[n]['v'][1]:.2f}+-{sv:.2f} "
          f"p90={S[n]['v'][3]:.2f} | f={S[n]['f']:.0f}")

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .3})
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.7))
a.fill_between(NS, [S[n]["g"][0] for n in NS], [S[n]["g"][2] for n in NS], color="#0d6efd", alpha=.18, label="±1 SEM")
a.plot(NS, [S[n]["g"][1] for n in NS], "o-", color="#0d6efd", label="P4Pf (mean)")
a.axhline(ref.mean(), ls="--", color="#d6336c", label="Production localization")
a.set_ylabel("Camera localization error vs GT [m]"); a.set_ylim(0, None); a.legend(fontsize=8, loc="upper right")
b.fill_between(NS, [S[n]["v"][0] for n in NS], [S[n]["v"][2] for n in NS], color="#20a464", alpha=.18, label="±1 SEM")
b.plot(NS, [S[n]["v"][1] for n in NS], "o-", color="#20a464", label="mean")
b.plot(NS, [S[n]["v"][3] for n in NS], "s--", ms=3, color="#f08c00", label="p90")
b.set_ylabel("Deviation from localized position [m]"); b.set_ylim(0, None); b.legend(fontsize=8, loc="upper right")
for x in (a, b):
    x.set_xscale("log"); x.set_xticks(NS); x.set_xticklabels([f"{n}\n({S[n]['n']})" for n in NS], fontsize=7)
    x.minorticks_off(); x.set_xlabel("Feature points used for P4Pf\n(queries with enough points)")
fig.tight_layout(); fig.savefig(HERE / "out" / "p4pf_error_vs_npoints.png", dpi=300); fig.savefig(HERE / "out" / "p4pf_error_vs_npoints.pdf")

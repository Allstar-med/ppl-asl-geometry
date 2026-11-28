"""Radius sweep, empty-construct mechanism, construct ceiling and wrong-case control (physical operator).
python -I supplementary_analyses.py --repo REPO --amos AMOS --out DIR
"""
import argparse, sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import npio

ORGANS = {"HR": (6, 2), "SR": (1, 3)}
RADII = (2.0, 3.0, 4.0, 5.0, 7.5, 10.0)
EXCLUDE = {("B", "amos_0297", "HR"): "duplicate segment name",
           ("B", "amos_0297", "SR"): "duplicate segment name",
           ("C", "amos_0043", "HR"): "undefined label LR_plane"}


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else np.nan


p = argparse.ArgumentParser()
p.add_argument("--repo", required=True); p.add_argument("--amos", required=True); p.add_argument("--out", required=True)
a = p.parse_args()
repo, amos, out = Path(a.repo), Path(a.amos), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
em = pd.read_csv(repo / "expert_annotations" / "manifest.csv")
em = em[em.status == "available"]

sweep, feas, ceil = [], [], []
store = {}  # (case, plane) -> dict(shape, spacing, iopr3 packed, experts packed)
for case in sorted(em.case_id.unique()):
    lab, aff = npio.read_nifti(amos / "labelsTr" / f"{case}.nii.gz")
    sp = npio.spacing_zyx_from_aff(aff)
    full = lab.shape
    idx = np.argwhere(np.isin(lab, [1, 2, 3, 6]))
    mg = np.ceil(25.0 / np.array(sp)).astype(int)
    lo = np.maximum(idx.min(0) - mg, 0); hi = np.minimum(idx.max(0) + mg + 1, full)
    crop = tuple(slice(l, h) for l, h in zip(lo, hi))
    labc = lab[crop]
    strat = "thick_5mm" if sp[0] >= 3 else "thin_le2.5mm"
    for plane, (la, lb) in ORGANS.items():
        A, B = labc == la, labc == lb
        if not A.any() or not B.any():
            feas.append(dict(case_id=case, plane=plane, stratum=strat, assessable=False,
                             reason="organ absent in reference labels"))
            continue
        dA = ndimage.distance_transform_edt(~A, sampling=sp)
        dB = ndimage.distance_transform_edt(~B, sampling=sp)
        outside = ~A & ~B
        min_gap = float(dB[A].min())  # min distance from organ-A voxel centres to organ B
        experts = {}
        for _, r in em[em.case_id == case].iterrows():
            key = (r.annotation_set, case, plane)
            if key in EXCLUDE:
                continue
            nm = npio.split_planes(r.segment_names)[0 if plane == "HR" else 1]
            try:
                ex = npio.load_segment_on_ref(repo / r.file, nm, full, aff)[crop]
            except KeyError:
                continue
            if ex.any():
                experts[r.annotation_set] = ex
        for rad in RADII:
            iopr = (dA <= rad) & (dB <= rad) & outside
            empty = not iopr.any()
            if rad == 3.0:
                mech = ("not empty" if not empty else
                        ("interorgan distance > 2r" if min_gap > 2 * rad else "through-plane sampling"))
                feas.append(dict(case_id=case, plane=plane, stratum=strat, spacing_z_mm=sp[0], assessable=True,
                                 min_interorgan_mm=min_gap, iopr_voxels=int(iopr.sum()), empty=empty, mechanism=mech))
                full_iopr = np.zeros(full, bool); full_iopr[crop] = iopr
                fe = {}
                for k, v in experts.items():
                    fv = np.zeros(full, bool); fv[crop] = v; fe[k] = np.packbits(fv)
                store[(case, plane)] = dict(shape=full, sp=np.round(sp, 4), iopr=np.packbits(full_iopr), ex=fe)
            for ann, ex in experts.items():
                d = 0.0 if empty else dice(iopr, ex)
                sweep.append(dict(case_id=case, plane=plane, annotator=ann, stratum=strat, radius_mm=rad,
                                  dice=d, iopr_empty=empty))
                if rad == 3.0:
                    k = int((ex & iopr).sum())
                    ceil.append(dict(case_id=case, plane=plane, annotator=ann, stratum=strat,
                                     ceiling=2 * k / (k + ex.sum())))
        print(case, plane, f"gap={min_gap:.1f}", flush=True)

sw = pd.DataFrame(sweep); fe = pd.DataFrame(feas); ce = pd.DataFrame(ceil)
sw.to_csv(out / "case_level_radius_sweep.csv", index=False)
fe.to_csv(out / "case_level_feasibility_r3.csv", index=False)
ce.to_csv(out / "case_level_ceiling_r3.csv", index=False)

# wrong-case control: IOPR of case i vs expert of case j (same plane, identical grid)
wc = []
keys = sorted(store)
for (ci, pi), (cj, pj) in itertools.permutations(keys, 2):
    if pi != pj or ci == cj:
        continue
    si, sj = store[(ci, pi)], store[(cj, pj)]
    if si["shape"] != sj["shape"] or not np.allclose(si["sp"], sj["sp"]):
        continue
    n = int(np.prod(si["shape"]))
    iopr = np.unpackbits(si["iopr"])[:n].astype(bool)
    if not iopr.any():
        continue
    for ann, pk in sj["ex"].items():
        ex = np.unpackbits(pk)[:n].astype(bool)
        wc.append(dict(iopr_case=ci, expert_case=cj, plane=pi, annotator=ann, dice=dice(iopr, ex)))
pd.DataFrame(wc).to_csv(out / "case_level_wrong_case.csv", index=False)

print(sw.groupby(["plane", "radius_mm"]).dice.mean().unstack().round(4))
print(sw.drop_duplicates(["case_id", "plane", "radius_mm"]).groupby("radius_mm").iopr_empty.sum())
print(fe[fe.assessable == True].groupby("mechanism").size())  # noqa: E712
print(fe[fe.mechanism == "through-plane sampling"][["case_id", "plane", "spacing_z_mm"]])
print(ce.groupby(["plane", "annotator"]).ceiling.mean().round(3))
print("wrong-case pairs", len(wc), "mean DSC", np.mean([w["dice"] for w in wc]) if wc else None)

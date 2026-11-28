"""Revision-2 final controls.
(1) Volume-matched controls for every assessable case/plane, including those with an empty IOPR (all predictions then
    empty, DSC = 0): V voxels outside both organs closest to organ A, to the kidney, or to the nearer organ.
(2) Exact displacement: each labelled voxel is an occupied cuboid; a shift of t voxels (t = k + f) gives fractional
    occupancy (1-f)*S_k + f*S_{k+1}, so every nominal shift is executable at any spacing.
python -I final_controls.py --repo REPO --amos AMOS --out DIR
"""
import argparse, sys, types
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import npio
ORGANS = {"HR": (6, 2), "SR": (1, 3)}
EXCLUDE = {("B", "amos_0297", "HR"), ("B", "amos_0297", "SR"), ("C", "amos_0043", "HR")}
SHIFTS = [2, 4, 6, 8, 10]
p = argparse.ArgumentParser(); p.add_argument("--repo"); p.add_argument("--amos"); p.add_argument("--out")
a = p.parse_args(); repo, amos, out = Path(a.repo), Path(a.amos), Path(a.out); out.mkdir(exist_ok=True)
sys.modules.setdefault("SimpleITK", types.ModuleType("SimpleITK")); sys.path.insert(0, str(repo / "src"))
from iopr.analysis import evaluate_masks  # noqa
em = pd.read_csv(repo / "expert_annotations" / "manifest.csv"); em = em[em.status == "available"]

def closest(dist, allowed, n):
    out_ = np.zeros(dist.size, bool)
    if n == 0: return out_.reshape(dist.shape)
    flat = np.where(allowed.ravel())[0]; order = np.lexsort((flat, dist.ravel()[flat]))[:n]
    out_[flat[order]] = True; return out_.reshape(dist.shape)

def ishift(m, k, ax):
    o = np.zeros_like(m)
    if k == 0: return m.copy()
    s = [slice(None)] * 3; d = [slice(None)] * 3
    if k > 0: s[ax] = slice(0, -k); d[ax] = slice(k, None)
    else: s[ax] = slice(-k, None); d[ax] = slice(0, k)
    o[tuple(d)] = m[tuple(s)]; return o

def frac_inter(S, T, t, ax):
    """|shift(S, t voxels, fractional) ∩ T| in voxel units."""
    k = int(np.floor(abs(t))); f = abs(t) - k; sg = 1 if t >= 0 else -1
    i0 = np.count_nonzero(ishift(S, sg * k, ax) & T)
    i1 = np.count_nonzero(ishift(S, sg * (k + 1), ax) & T) if f > 0 else 0
    return (1 - f) * i0 + f * i1

vm_rows, dz_rows = [], []
for case in sorted(em.case_id.unique()):
    lab, aff = npio.read_nifti(amos / "labelsTr" / f"{case}.nii.gz")
    sp = npio.spacing_zyx_from_aff(aff); full = lab.shape
    idx = np.argwhere(np.isin(lab, [1, 2, 3, 6])); mg = np.ceil(25.0 / np.array(sp)).astype(int)
    lo = np.maximum(idx.min(0) - mg, 0); hi = np.minimum(idx.max(0) + mg + 1, full)
    crop = tuple(slice(l, h) for l, h in zip(lo, hi)); labc = lab[crop]; del lab
    strat = "thick_5mm" if sp[0] >= 3 else "thin_le2.5mm"
    for plane, (la, lb) in ORGANS.items():
        A, B = labc == la, labc == lb
        if not A.any() or not B.any(): continue
        dA = ndimage.distance_transform_edt(~A, sampling=sp); dB = ndimage.distance_transform_edt(~B, sampling=sp)
        outside = ~A & ~B; iopr = (dA <= 3.0) & (dB <= 3.0) & outside; V = int(iopr.sum())
        cons = {"IOPR": iopr, "VM_A": closest(dA, outside, V), "VM_kidney": closest(dB, outside, V),
                "VM_nearest": closest(np.minimum(dA, dB), outside, V)}
        del dA, dB
        for _, r in em[em.case_id == case].iterrows():
            if (r.annotation_set, case, plane) in EXCLUDE: continue
            nm = npio.split_planes(r.segment_names)[0 if plane == "HR" else 1]
            try: ex = npio.load_segment_on_ref(repo / r.file, nm, full, aff)[crop]
            except KeyError: continue
            if not ex.any(): continue
            base = dict(case_id=case, plane=plane, annotator=r.annotation_set, stratum=strat, iopr_voxels=V)
            for k, pred in cons.items():
                rec = dict(base, construct=k)
                if V == 0: rec.update(dice=0.0, nsd_2mm=0.0)
                else:
                    m = evaluate_masks(pred, ex, sp, [2.0], 0); rec.update(dice=m["dice"], nsd_2mm=m["nsd_2mm"])
                vm_rows.append(rec)
            nE = ex.sum()
            for ax, axname in [(0, "craniocaudal"), (1, "in_plane"), (2, "in_plane")]:
                for mm in SHIFTS:
                    for sg in (1, -1):
                        t = sg * mm / sp[ax]
                        di = 2 * frac_inter(ex, iopr, t, ax) / (nE + V) if V else 0.0
                        ds = 2 * frac_inter(ex, ex, t, ax) / (2 * nE)
                        dz_rows.append(dict(base, axis=axname, axis_index=ax, shift_mm=mm, sign=sg,
                                            iopr_dice=di, self_dice=ds))
        print(case, plane, V, flush=True)
    pd.DataFrame(vm_rows).to_csv(out / "case_level_volume_matched.csv", index=False); pd.DataFrame(dz_rows).to_csv(out / "case_level_displacement_exact.csv", index=False)
print("done")

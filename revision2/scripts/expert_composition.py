"""Where do expert voxels lie relative to the reference organ masks? (construct-mismatch analysis)
For each case/plane/annotator: fraction of expert voxels inside organ A, inside organ B, outside both;
for outside voxels: fraction within r of A, of B, of both (= share IOPR can reach);
IOPR recall/precision vs expert; expert thickness proxy (volume / axial-projected area).
python -I expert_composition.py --repo REPO --amos AMOS --out CSV [--radius 3]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import npio
ORGANS = {"HR": (6, 2), "SR": (1, 3)}

p = argparse.ArgumentParser()
p.add_argument("--repo", required=True); p.add_argument("--amos", required=True)
p.add_argument("--out", required=True); p.add_argument("--radius", type=float, default=3.0)
a = p.parse_args()
repo, amos = Path(a.repo), Path(a.amos)
em = pd.read_csv(repo / "expert_annotations" / "manifest.csv")
em = em[em.status == "available"]
rows = []
for case in sorted(em.case_id.unique()):
    lab, aff = npio.read_nifti(amos / "labelsTr" / f"{case}.nii.gz")
    sp = npio.spacing_zyx_from_aff(aff)
    idx = np.argwhere(np.isin(lab, [1, 2, 3, 6]))
    mg = np.ceil(25.0 / np.array(sp)).astype(int)
    lo = np.maximum(idx.min(0) - mg, 0); hi = np.minimum(idx.max(0) + mg + 1, lab.shape)
    crop = tuple(slice(l, h) for l, h in zip(lo, hi))
    full_shape = lab.shape
    lab = np.ascontiguousarray(lab[crop])
    vox = float(np.prod(sp))
    for plane, (la, lb) in ORGANS.items():
        A, B = lab == la, lab == lb
        if not A.any() or not B.any():
            continue
        dA = ndimage.distance_transform_edt(~A, sampling=sp)
        dB = ndimage.distance_transform_edt(~B, sampling=sp)
        out = ~A & ~B
        iopr = (dA <= a.radius) & (dB <= a.radius) & out
        for _, r in em[em.case_id == case].iterrows():
            if (r.annotation_set == "B" and case == "amos_0297") or (r.annotation_set == "C" and case == "amos_0043" and plane == "HR"):
                continue  # adjudication rules stated in the Methods
            nm = npio.split_planes(r.segment_names)[0 if plane == "HR" else 1]
            try:
                ex = npio.load_segment_on_ref(repo / r.file, nm, full_shape, aff)[crop]
            except KeyError:
                continue
            n = int(ex.sum())
            if n == 0:
                continue
            eo = ex & out
            no = max(int(eo.sum()), 1)
            rows.append(dict(
                case_id=case, plane=plane, annotator=r.annotation_set, spacing_z_mm=sp[0],
                stratum="thick_5mm" if sp[0] >= 3 else "thin_le2.5mm",
                expert_ml=n * vox / 1000, iopr_ml=iopr.sum() * vox / 1000,
                frac_in_organA=float((ex & A).sum() / n), frac_in_organB=float((ex & B).sum() / n),
                frac_outside=float(eo.sum() / n),
                out_frac_within_r_of_A=float((eo & (dA <= a.radius)).sum() / no),
                out_frac_within_r_of_B=float((eo & (dB <= a.radius)).sum() / no),
                out_frac_within_r_of_both=float((eo & iopr).sum() / no),
                out_median_dA_mm=float(np.median(dA[eo])) if eo.any() else np.nan,
                out_median_dB_mm=float(np.median(dB[eo])) if eo.any() else np.nan,
                out_p90_max_dAdB_mm=float(np.percentile(np.maximum(dA[eo], dB[eo]), 90)) if eo.any() else np.nan,
                # craniocaudal extent: which axial levels each construct occupies
                ex_levels=int(ex.any((1, 2)).sum()), iopr_levels=int(iopr.any((1, 2)).sum()),
                expert_levels_covered_by_iopr=float((ex.any((1, 2)) & iopr.any((1, 2))).sum() / max(ex.any((1, 2)).sum(), 1)),
                iopr_levels_covered_by_expert=float((ex.any((1, 2)) & iopr.any((1, 2))).sum() / max(iopr.any((1, 2)).sum(), 1)),
                both_organ_levels=int((A.any((1, 2)) & B.any((1, 2))).sum()),
                iopr_recall=float((ex & iopr).sum() / n),
                iopr_precision=float((ex & iopr).sum() / max(iopr.sum(), 1)),
            ))
        print(case, plane, flush=True)
df = pd.DataFrame(rows)
df.to_csv(a.out, index=False)
print(df.groupby("plane")[[c for c in df.columns if c.startswith(("frac", "out_", "iopr_"))]].mean().round(3).T)

"""Merge per-case outputs from run_all_cases.sh and produce all revision-2 summary tables.
python -I merge_results.py RES_DIR OUT_DIR
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

res, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def cat(name):
    parts = [pd.read_csv(p) for p in sorted(res.glob(f"amos_*/{name}")) if p.stat().st_size > 1]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


m, t, e = cat("matched_and_controls.csv"), cat("translation.csv"), cat("expert_pairs.csv")
m["reason"] = m.get("reason", pd.Series(dtype=object)).astype(object)
m.loc[m.construct == "both_organ_slices_baseline", "dice"] = np.nan  # slab: only the axial metric is meaningful

# Repository rule: a segment name that occurs twice is ambiguous -> excluded
# (annotator B, amos_0297: two segments named "Hepatorenal Recess").
# Adjudication rules stated in the Methods (applied identically to every analysis)
EXCLUDE = {("B", "amos_0297", "HR"): "duplicate segment name; plane not uniquely assignable",
           ("B", "amos_0297", "SR"): "duplicate segment name; plane not uniquely assignable",
           ("C", "amos_0043", "HR"): "undefined segment label LR_plane"}
for (ann, case, plane), why in EXCLUDE.items():
    sel = (m.annotator == ann) & (m.case_id == case) & (m.plane == plane)
    m.loc[sel, "included"] = False
    m.loc[sel, "reason"] = why
    t = t[~((t.annotator == ann) & (t.case_id == case) & (t.plane == plane))]
    e = e[~((e.case_id == case) & (e.plane == plane) & e.pair.str.contains(ann))]

m.to_csv(out / "case_level_matched_and_controls.csv", index=False)
t.to_csv(out / "case_level_translation.csv", index=False)
e.to_csv(out / "case_level_expert_pairs.csv", index=False)

METRICS = ["dice", "nsd_2mm", "assd_mm", "hd95_mm", "occupied_slice_overlap"]


def summ(df, keys, cols):
    cols = [c for c in cols if c in df]
    spec = {}
    for c in cols:
        spec[f"{c}_mean"] = (c, "mean")
        spec[f"{c}_sd"] = (c, "std")
        spec[f"{c}_n"] = (c, "count")
    return df.groupby(keys, dropna=False).agg(**spec).reset_index()


mi = m[m.included == True]  # noqa: E712
# IOPR empty -> DSC 0 counts in the primary analysis as in the manuscript; record both
mi = mi.copy()
summ(mi, ["plane", "construct", "annotator"], METRICS).to_csv(out / "T_matched_by_annotator.csv", index=False)
summ(mi, ["plane", "construct"], METRICS).to_csv(out / "T_matched_pooled.csv", index=False)
summ(mi, ["plane", "stratum", "construct", "annotator"], METRICS).to_csv(out / "T_matched_by_stratum_annotator.csv", index=False)
summ(mi, ["plane", "stratum", "construct"], METRICS).to_csv(out / "T_matched_by_stratum_pooled.csv", index=False)

# paired test IOPR vs each single-organ control (Wilcoxon on case-annotator pairs)
from scipy.stats import wilcoxon
rows = []
for plane in ("HR", "SR"):
    base = mi[(mi.plane == plane) & (mi.construct == "IOPR")].set_index(["case_id", "annotator"])
    for ctrl in ("single_organ_A_shell", "single_organ_B_shell", "either_organ_shell"):
        c = mi[(mi.plane == plane) & (mi.construct == ctrl)].set_index(["case_id", "annotator"])
        for met in ("dice", "nsd_2mm", "occupied_slice_overlap"):
            j = base[[met]].join(c[[met]], rsuffix="_c", how="inner").dropna()
            d = j[met] - j[f"{met}_c"]
            p = wilcoxon(d).pvalue if (d != 0).any() else np.nan
            rows.append(dict(plane=plane, control=ctrl, metric=met, n_pairs=len(j),
                             iopr_mean=j[met].mean(), control_mean=j[f"{met}_c"].mean(),
                             mean_diff=d.mean(), median_diff=d.median(),
                             iopr_better_frac=(d > 0).mean(), wilcoxon_p=p))
pd.DataFrame(rows).to_csv(out / "T_iopr_vs_single_organ_tests.csv", index=False)

# translations (sub-voxel no-ops excluded), plus 0-mm reference from matched IOPR / self=1
tv = t[~t.subvoxel_noop]
tcols = ["iopr_dice", "iopr_axial", "self_dice", "self_axial"]
summ(tv, ["plane", "nominal_mm"], tcols).to_csv(out / "T_translation.csv", index=False)
summ(tv, ["plane", "stratum", "nominal_mm"], tcols).to_csv(out / "T_translation_by_stratum.csv", index=False)
summ(tv, ["plane", "axis", "nominal_mm"], tcols).to_csv(out / "T_translation_by_axis.csv", index=False)
t.groupby(["stratum", "axis", "nominal_mm"]).subvoxel_noop.mean().reset_index().to_csv(
    out / "T_translation_subvoxel_noop_rate.csv", index=False)

summ(e, ["plane", "pair"], METRICS).to_csv(out / "T_expert_pairs.csv", index=False)
summ(e, ["plane", "stratum", "pair"], METRICS).to_csv(out / "T_expert_pairs_by_stratum.csv", index=False)
summ(e, ["plane", "stratum"], METRICS).to_csv(out / "T_expert_pairs_by_stratum_pooled.csv", index=False)

# empty IOPR by stratum
iop = m[(m.construct == "IOPR") & (m.included == True)].drop_duplicates(["case_id", "plane"])  # noqa: E712
iop.groupby(["plane", "stratum"]).iopr_empty.agg(["sum", "count"]).reset_index().to_csv(
    out / "T_empty_iopr_by_stratum.csv", index=False)
qc = m[m.included == False][["case_id", "plane", "annotator", "reason"]]  # noqa: E712
qc.to_csv(out / "T_excluded_rows.csv", index=False)
print("cases:", m.case_id.nunique(), "| matched rows:", len(m), "| translation rows:", len(t))

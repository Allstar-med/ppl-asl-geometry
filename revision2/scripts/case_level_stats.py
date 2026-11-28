"""Case-level inference (the examination is the independent unit).
Within each case and region, annotator-level values are first averaged; tests and bootstrap CIs then
operate on one value per case. 10,000 case-level bootstrap resamples, fixed seed.
python -I case_level_stats.py MERGED_DIR SUPP_DIR OUT_DIR
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu

M, S, O = map(Path, sys.argv[1:4]); O.mkdir(parents=True, exist_ok=True)
EXCL = {("B", "amos_0297", "HR"), ("B", "amos_0297", "SR"), ("C", "amos_0043", "HR")}
NBOOT, SEED = 10_000, 20261128
rng = np.random.default_rng(SEED)


def drop_excl(df, ann="annotator"):
    keep = [(a, c, p) not in EXCL for a, c, p in zip(df[ann], df.case_id, df.plane)]
    return df[keep]


def boot_mean(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    b = x[rng.integers(0, len(x), (NBOOT, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def rank_biserial(d):
    d = np.asarray(d, float); d = d[d != 0]
    if not len(d):
        return np.nan
    r = pd.Series(np.abs(d)).rank().values
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def paired(case_a, case_b, label, metric, plane):
    j = pd.concat([case_a.rename("a"), case_b.rename("b")], axis=1).dropna()
    d = j.a - j.b
    mu, lo, hi = boot_mean(d)
    p = wilcoxon(d).pvalue if (d != 0).any() else np.nan
    return dict(plane=plane, comparison=label, metric=metric, n_cases=len(j),
                iopr_mean=j.a.mean(), control_mean=j.b.mean(), mean_diff=mu, ci_low=lo, ci_high=hi,
                median_diff=d.median(), cases_iopr_better=int((d > 0).sum()), rank_biserial=rank_biserial(d),
                wilcoxon_p=p)


m = pd.read_csv(M / "case_level_matched_and_controls.csv"); m = drop_excl(m[m.included == True])  # noqa: E712
t = drop_excl(pd.read_csv(M / "case_level_translation.csv"))
e = pd.read_csv(M / "case_level_expert_pairs.csv")


def case_mean(df, construct, metric):
    s = df[df.construct == construct]
    return s.groupby(["plane", "case_id"])[metric].mean()


rows = []
controls = [("single_organ_A_shell", m, "Organ-A shell (liver/spleen)"),
            ("single_organ_B_shell", m, "Kidney shell"),
            ("either_organ_shell", m, "Union of shells")]
for plane in ("HR", "SR"):
    for metric in ("dice", "nsd_2mm"):
        for key, src, label in controls:
            ref = m
            a = case_mean(ref, "IOPR", metric)
            b = case_mean(src, key, metric)
            if plane not in a.index.get_level_values(0) or plane not in b.index.get_level_values(0):
                continue
            rows.append(paired(a.loc[plane], b.loc[plane], label, metric, plane))
    for key, label in (("ctrl_translate_z+20mm_physical", "20-mm translation"),
                       ("ctrl_wrong_plane_physical", "Wrong plane")):
        a = case_mean(m, "IOPR", "dice").loc[plane]; b = case_mean(m, key, "dice").loc[plane]
        rows.append(paired(a, b, label, "dice", plane))
spec = pd.DataFrame(rows)
spec.to_csv(O / "S_case_level_specificity.csv", index=False)

# ---- translations by actual physical displacement ----
t = t.copy()
t["direction"] = np.where(t.axis == "z", "craniocaudal", "in-plane")
t["actual_mm"] = t.applied_mm.round(1)
t["actual_bin_mm"] = np.where(t.direction == "in-plane", t.applied_mm.round(0), t.applied_mm.round(1))
iopr0 = case_mean(m, "IOPR", "dice")
trs = []
for (plane, direction, stratum, bin_), g in t[~t.subvoxel_noop].groupby(["plane", "direction", "stratum", "actual_bin_mm"]):
    cm = g.groupby("case_id")[["iopr_dice", "self_dice"]].mean()
    if len(cm) < 3:
        continue
    mu, lo, hi = boot_mean(cm.iopr_dice); smu, slo, shi = boot_mean(cm.self_dice)
    base = iopr0.loc[plane].reindex(cm.index)
    dmu, dlo, dhi = boot_mean(base - cm.iopr_dice)
    trs.append(dict(plane=plane, direction=direction, stratum=stratum, actual_mm=bin_, n_cases=len(cm),
                    nominal_mm_included=",".join(str(int(v)) for v in sorted(g.nominal_mm.unique())),
                    iopr_dice=mu, iopr_ci_low=lo, iopr_ci_high=hi, self_dice=smu, self_ci_low=slo, self_ci_high=shi,
                    drop_from_matched=dmu, drop_ci_low=dlo, drop_ci_high=dhi))
tr = pd.DataFrame(trs).sort_values(["plane", "direction", "stratum", "actual_mm"])
tr.to_csv(O / "S_translation_actual_displacement.csv", index=False)
# pooled over strata for in-plane (displacements equal nominal +/- sub-voxel rounding)
tp = []
for (plane, direction, bin_), g in t[~t.subvoxel_noop].groupby(["plane", "direction", "actual_bin_mm"]):
    cm = g.groupby("case_id")[["iopr_dice", "self_dice"]].mean()
    if len(cm) < 3:
        continue
    mu, lo, hi = boot_mean(cm.iopr_dice); smu, slo, shi = boot_mean(cm.self_dice)
    tp.append(dict(plane=plane, direction=direction, actual_mm=bin_, n_cases=len(cm), iopr_dice=mu, iopr_ci_low=lo,
                   iopr_ci_high=hi, self_dice=smu, self_ci_low=slo, self_ci_high=shi))
pd.DataFrame(tp).sort_values(["plane", "direction", "actual_mm"]).to_csv(O / "S_translation_actual_pooled.csv", index=False)

# ---- slice-thickness strata, case level ----
st = []
iopr_case = m[m.construct == "IOPR"].groupby(["plane", "stratum", "case_id"]).dice.mean()
exp_case = e.groupby(["plane", "stratum", "case_id"]).dice.mean()
for plane in ("HR", "SR"):
    for name, ser in (("IOPR-expert", iopr_case), ("Expert-expert", exp_case)):
        thin = ser.loc[(plane, "thin_le2.5mm")]; thick = ser.loc[(plane, "thick_5mm")]
        a1 = boot_mean(thin); a2 = boot_mean(thick)
        p = mannwhitneyu(thin, thick).pvalue
        st.append(dict(plane=plane, measure=name, thin_n=len(thin), thin_mean=a1[0], thin_ci=f"{a1[1]:.3f}-{a1[2]:.3f}",
                       thick_n=len(thick), thick_mean=a2[0], thick_ci=f"{a2[1]:.3f}-{a2[2]:.3f}", mannwhitney_p=p))
    # IOPR-expert minus expert-expert within case, by stratum
    for strat in ("thin_le2.5mm", "thick_5mm"):
        a = iopr_case.loc[(plane, strat)]; b = exp_case.loc[(plane, strat)]
        j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna(); d = j.a - j.b
        mu, lo, hi = boot_mean(d)
        st.append(dict(plane=plane, measure=f"IOPR minus expert-expert ({strat})", thin_n=len(j), thin_mean=mu,
                       thin_ci=f"{lo:.3f}-{hi:.3f}", mannwhitney_p=wilcoxon(d).pvalue if (d != 0).any() else np.nan))
pd.DataFrame(st).to_csv(O / "S_slice_thickness_case_level.csv", index=False)

# ---- wrong-case control with the prespecified definition (empty IOPR sources count as DSC 0) ----
wc = pd.read_csv(S / "case_level_wrong_case.csv")
print("spec rows", len(spec)); print(spec[["plane", "comparison", "metric", "n_cases", "iopr_mean", "control_mean",
                                           "mean_diff", "ci_low", "ci_high", "cases_iopr_better", "rank_biserial",
                                           "wilcoxon_p"]].round(4).to_string())
print(tr[tr.direction == "craniocaudal"][["plane", "stratum", "actual_mm", "n_cases", "iopr_dice", "self_dice"]].round(3).to_string())
print(pd.DataFrame(tp).sort_values(["plane", "direction", "actual_mm"]).query("direction=='in-plane'")[["plane", "actual_mm", "n_cases", "iopr_dice", "iopr_ci_low", "iopr_ci_high", "self_dice"]].round(3).to_string())
print(pd.DataFrame(st).round(4).to_string())

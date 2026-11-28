"""Case-level statistics for the final volume-matched controls and exact displacements.
python -I final_controls_stats.py RESULTS_DIR RESULTS_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
V, O = map(Path, sys.argv[1:3]); rng = np.random.default_rng(20261128)
def boot(x):
    x = np.asarray(x, float); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
def rb(d):
    d = d[d != 0]; r = pd.Series(np.abs(d)).rank().values; return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()
vm = pd.read_csv(V / "case_level_volume_matched.csv"); rows = []
lab = {"VM_A": "Volume-matched organ-A shell", "VM_kidney": "Volume-matched kidney shell", "VM_nearest": "Volume-matched nearest-organ shell"}
for plane in ("HR", "SR"):
    for met in ("dice", "nsd_2mm"):
        cm = vm[vm.plane == plane].groupby(["case_id", "construct"])[met].mean().unstack()
        for k, l in lab.items():
            d = (cm.IOPR - cm[k]).values; mu, lo, hi = boot(d)
            rows.append(dict(plane=plane, comparison=l, metric=met, n_cases=len(d), iopr_mean=cm.IOPR.mean(),
                             control_mean=cm[k].mean(), mean_diff=mu, ci_low=lo, ci_high=hi, median_diff=np.median(d),
                             cases_iopr_better=int((d > 0).sum()), cases_tied=int((d == 0).sum()),
                             rank_biserial=rb(d), wilcoxon_p=wilcoxon(d[d != 0]).pvalue))
pd.DataFrame(rows).to_csv(O / "S_volume_matched.csv", index=False)
dz = pd.read_csv(V / "case_level_displacement_exact.csv"); out = []
for keys in (["plane", "axis", "shift_mm"], ["plane", "axis", "stratum", "shift_mm"]):
    for g, s in dz.groupby(keys):
        c = s.groupby("case_id")[["iopr_dice", "self_dice"]].mean()
        r = dict(zip(keys, g)); r.setdefault("stratum", "all"); r["n_cases"] = len(c)
        for col in ("iopr_dice", "self_dice"):
            mu, lo, hi = boot(c[col]); r.update({col: mu, col + "_lo": lo, col + "_hi": hi})
        out.append(r)
pd.DataFrame(out).to_csv(O / "S_displacement_exact.csv", index=False)
# zero-shift reference from the same rows
b0 = vm[vm.construct == "IOPR"].groupby(["plane", "stratum", "case_id"]).dice.mean()
print(pd.DataFrame(rows)[["plane", "comparison", "metric", "n_cases", "iopr_mean", "control_mean", "mean_diff", "ci_low", "ci_high", "cases_iopr_better", "cases_tied", "rank_biserial", "wilcoxon_p"]].round(4).to_string())
print(pd.DataFrame(out).round(3).to_string())
print(b0.groupby(["plane", "stratum"]).mean().round(3), b0.groupby("plane").mean().round(4))
# Merge the equal-volume rows into the case-level specificity table used for Supplementary Table 2.
sp = O / "S_case_level_specificity.csv"
if sp.exists():
    s0 = pd.read_csv(sp); s0 = s0[~s0.comparison.str.startswith("Volume-matched")]
    s1 = pd.concat([s0, pd.DataFrame(rows).drop(columns=["cases_tied"])], ignore_index=True)
    order = {k: i for i, k in enumerate(["Organ-A shell (liver/spleen)", "Kidney shell", "Union of shells",
             "Volume-matched organ-A shell", "Volume-matched kidney shell", "Volume-matched nearest-organ shell",
             "20-mm translation", "Wrong plane"])}
    s1["_o"] = s1.comparison.map(order)
    s1.sort_values(["plane", "metric", "_o"]).drop(columns="_o").to_csv(sp, index=False)

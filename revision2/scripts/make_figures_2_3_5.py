"""Figures 2, 3 and 5. All panels are computed from the case-level CSVs.
python -I make_figures_2_3_5.py RESULTS RESULTS RESULTS OUTDIR
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D

M, S, ST, O = map(Path, sys.argv[1:5]); O.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.3, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "svg.fonttype": "none", "lines.linewidth": 1.0})
HR, SR = "#24445C", "#3A8F8C"
PC = {"HR": HR, "SR": SR}
EXP = {"A": "#E69F00", "B": "#3FA7D6", "C": "#D9579B"}
GREY, LGREY, GOLD, RED = "#7D8794", "#C9CFD6", "#D4983A", "#B5524F"
MM = 1 / 25.4
W2 = 180 * MM
RNG = np.random.default_rng(20261128)
EXCL = {("B", "amos_0297", "HR"), ("B", "amos_0297", "SR"), ("C", "amos_0043", "HR")}


def keep(df, ann="annotator"):
    return df[[(a, c, p) not in EXCL for a, c, p in zip(df[ann], df.case_id, df.plane)]]


def boot(x, n=10000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    b = x[RNG.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def letter(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def strip(ax, x, vals, col, w=0.28, s=5, alpha=0.55, mean=True, marker="o"):
    vals = np.asarray(vals, float); vals = vals[~np.isnan(vals)]
    jit = RNG.uniform(-w / 2, w / 2, len(vals))
    ax.scatter(x + jit, vals, s=s, color=col, alpha=alpha, lw=0, zorder=2, marker=marker)
    if mean:
        mu, lo, hi = boot(vals)
        ax.plot([x - w / 1.6, x + w / 1.6], [mu, mu], color="black", lw=1.1, zorder=4, solid_capstyle="butt")
        ax.plot([x, x], [lo, hi], color="black", lw=0.8, zorder=4)
    return vals


m = keep(pd.read_csv(M / "case_level_matched_and_controls.csv"))
m = m[m.included == True]  # noqa: E712
e = pd.read_csv(M / "case_level_expert_pairs.csv")
comp = keep(pd.read_csv(M / "T_expert_composition.csv"))
ce = keep(pd.read_csv(S / "case_level_ceiling_r3.csv"))
sw = keep(pd.read_csv(S / "case_level_radius_sweep.csv"))
fe = pd.read_csv(S / "case_level_feasibility_r3.csv")
spec = pd.read_csv(ST / "S_case_level_specificity.csv")
spec = pd.concat([spec[~spec.comparison.str.startswith("Volume-matched")], pd.read_csv(ST / "S_volume_matched.csv")])
vm4 = pd.read_csv(M / "case_level_volume_matched.csv"); dx = pd.read_csv(ST / "S_displacement_exact.csv")
wc = pd.read_csv(S / "case_level_wrong_case.csv")




from matplotlib.patches import FancyBboxPatch as _FBP
SEC_EC, SEC_T = "#B9C3CD", "#5A6B7B"
def sections(fig, titles, pad=0.008):
    """Group axes into rows (top to bottom) and draw a thin rounded frame with a centred section title
    above each row, in the style of Nature Methods / npj figures."""
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    axs = [a for a in fig.axes if a.get_visible()]
    rows = {}
    for a in axs:
        yc = round(a.get_position().y0 + a.get_position().height / 2, 1); rows.setdefault(yc, []).append(a)
    keys = sorted(rows, reverse=True)
    bg = fig.add_axes([0, 0, 1, 1], zorder=-10); bg.set_axis_off(); bg.set_xlim(0, 1); bg.set_ylim(0, 1)
    for key, title in zip(keys, titles):
        bbs = [inv.transform(a.get_tightbbox(rend)) for a in rows[key]]
        x0 = min(b[0][0] for b in bbs) - pad; y0 = min(b[0][1] for b in bbs) - pad
        y1 = max(b[1][1] for b in bbs) + pad
        x0, x1 = max(x0, 0.004), 0.996
        bg.add_patch(_FBP((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.01", fc="none", ec=SEC_EC, lw=0.6))
        bg.text((x0 + x1) / 2, y1 + 0.006, title, ha="center", va="bottom", fontsize=7, fontweight="bold", color=SEC_T)


def save(fig, name):
    fig.savefig(O / f"{name}.pdf"); fig.savefig(O / f"{name}.png", dpi=600)
    fig.savefig(O / f"{name}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


# =====================================================================================================
# Figure 2 — expert spatial agreement and the IOPR (case-level)
# =====================================================================================================
fig = plt.figure(figsize=(W2, 118 * MM))
gs = fig.add_gridspec(2, 3, wspace=0.42, hspace=0.95, left=0.075, right=0.985, top=0.9, bottom=0.16)
groups = [("A–B", "pair", "A-B"), ("B–C", "pair", "B-C"), ("A–C", "pair", "A-C"),
          ("IOPR–A", "ann", "A"), ("IOPR–B", "ann", "B"), ("IOPR–C", "ann", "C")]


def series(plane, kind, key, metric):
    if kind == "pair":
        return e[(e.plane == plane) & (e.pair == key)][metric]
    return m[(m.plane == plane) & (m.construct == "IOPR") & (m.annotator == key)][metric]


panels = [("dice", "DSC", (0, 0.8), "volumetric overlap"), ("assd_mm", "ASSD (mm)", (0, 32), "surface distance"),
          ("occupied_slice_overlap", "Axial-level overlap", (0, 1.05), "craniocaudal agreement")]
for row, plane in enumerate(("HR", "SR")):
    for col, (met, lab, ylim, ttl) in enumerate(panels):
        ax = fig.add_subplot(gs[row, col])
        for i, (gl, kind, key) in enumerate(groups):
            c = LGREY if kind == "pair" else PC[plane]
            strip(ax, i + (0.4 if i >= 3 else 0), series(plane, kind, key, met), c)
        ax.set_xticks([0, 1, 2, 3.4, 4.4, 5.4]); ax.set_xticklabels([g[0] for g in groups], rotation=40, ha="right")
        ax.set_ylim(*ylim); ax.set_ylabel(lab)
        ax.axvline(2.7, color=LGREY, lw=0.5, ls=":")
        name = "HR" if plane == "HR" else "SR"
        
        letter(ax, "abcdef"[row * 3 + col])
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=LGREY, ms=3.2, label="Surgeon–surgeon (case-level)"),
                    Line2D([], [], marker="o", ls="", color=HR, ms=3.2, label="IOPR–surgeon, HR"),
                    Line2D([], [], marker="o", ls="", color=SR, ms=3.2, label="IOPR–surgeon, SR"),
                    Line2D([], [], color="black", lw=1.1, label="Mean and 95% bootstrap CI")],
           loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.005))
sections(fig, ["Hepatorenal region", "Splenorenal region"])
save(fig, "Fig2_expert_agreement")

# =====================================================================================================
# Figure 3 — validity and limits of the IOPR
# =====================================================================================================
fig = plt.figure(figsize=(W2, 116 * MM))
gs = fig.add_gridspec(2, 3, wspace=0.5, hspace=0.72, left=0.07, right=0.985, top=0.885, bottom=0.08)

# a: observed DSC vs construct ceiling per annotator
ax = fig.add_subplot(gs[0, 0])
k = 0; ticks = []
for plane in ("HR", "SR"):
    for ann in "ABC":
        obs = m[(m.plane == plane) & (m.construct == "IOPR") & (m.annotator == ann)].dice
        cl = ce[(ce.plane == plane) & (ce.annotator == ann)].ceiling
        for off, v, mk, fc in ((-0.13, obs, "o", PC[plane]), (0.13, cl, "D", "white")):
            mu, lo, hi = boot(v)
            ax.errorbar(k + off, mu, yerr=[[mu - lo], [hi - mu]], fmt=mk, ms=3.4, mfc=fc, mec=PC[plane] if mk == "o" else GOLD,
                        mew=1.0, color=PC[plane] if mk == "o" else GOLD, elinewidth=0.8, capsize=1.5)
        ticks.append(f"{plane}-{ann}"); k += 1
ax.set_xticks(range(6)); ax.set_xticklabels(ticks, rotation=40, ha="right"); ax.set_ylim(0, 0.45)
ax.set_ylabel("DSC (mean, 95% CI)")
ax.legend(handles=[Line2D([], [], marker="o", ls="", color="k", ms=3.4, label="Observed"),
                   Line2D([], [], marker="D", ls="", mfc="white", mec=GOLD, ms=3.4, label="Ceiling of the support")],
          frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.97), columnspacing=0.8)
letter(ax, "a")

# b: radius sensitivity + number of empty constructs
ax = fig.add_subplot(gs[0, 1])
for plane in ("HR", "SR"):
    rows = []
    for rad, g in sw[sw.plane == plane].groupby("radius_mm"):
        cm = g.groupby("case_id").dice.mean(); rows.append((rad, *boot(cm)))
    rr = np.array(rows)
    ax.fill_between(rr[:, 0], rr[:, 2], rr[:, 3], color=PC[plane], alpha=0.15, lw=0)
    ax.plot(rr[:, 0], rr[:, 1], "-o", ms=2.8, color=PC[plane], label=plane)
ax.axvline(3, color=GOLD, ls="--", lw=0.8); ax.text(3.15, 0.285, "prespecified r = 3 mm", fontsize=5.8, color="#8A6A2B", va="top")
ax.set_xlabel("Radius r (mm)"); ax.set_ylabel("IOPR–surgeon DSC (case mean)"); ax.set_ylim(0, 0.3)
ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
emp = sw.drop_duplicates(["case_id", "plane", "radius_mm"]).groupby("radius_mm").iopr_empty.sum()
ax2.bar(emp.index, emp.values, width=0.5, color=LGREY, alpha=0.55, zorder=0)
for xv, yv in emp.items():
    ax2.text(xv + 0.32, yv + 0.3, str(int(yv)), ha="left", fontsize=5.4, color=GREY)
ax2.set_ylim(0, 60); ax2.set_ylabel("Empty constructs (of 79)", color=GREY); ax2.tick_params(axis="y", colors=GREY)
ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.93)); letter(ax, "b")

# c: empty-construct mechanism: minimum interorgan distance vs slice spacing
ax = fig.add_subplot(gs[0, 2])
f = fe[fe.assessable == True].copy()  # noqa: E712
cols = {"not empty": LGREY, "interorgan distance > 2r": RED, "through-plane sampling": GOLD}
for mech, g in f.groupby("mechanism"):
    jit = RNG.uniform(-0.18, 0.18, len(g))
    ax.scatter(g.spacing_z_mm + jit, g.min_interorgan_mm.clip(upper=19.5), s=9 if mech != "not empty" else 5,
               color=cols[mech], lw=0, alpha=0.9 if mech != "not empty" else 0.6, label=f"{mech} (n = {len(g)})",
               marker="o" if mech == "not empty" else "s")
ax.axhline(6, color="black", lw=0.6, ls="--"); ax.text(3.6, 6.4, "2r = 6 mm", fontsize=5.8)
ax.set_xlabel("Slice spacing (mm)"); ax.set_ylabel("Minimum interorgan distance (mm)")
ax.set_xticks([2, 2.5, 5]); ax.set_xlim(1.3, 5.9); ax.set_ylim(-0.5, 20.5)
ax.set_yticks([0, 5, 10, 15, 19.5]); ax.set_yticklabels(["0", "5", "10", "15", "≥20"])
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=5.6, handletextpad=0.2)
letter(ax, "c")

# d: craniocaudal directional coverage
ax = fig.add_subplot(gs[1, 0])
for j, plane in enumerate(("HR", "SR")):
    s = comp[comp.plane == plane]
    for i, col in enumerate(("iopr_levels_covered_by_expert", "expert_levels_covered_by_iopr")):
        x = i + (j - 0.5) * 0.36
        v = s[col].dropna()
        strip(ax, x, v, PC[plane], w=0.24, mean=False)
        ax.plot([x - 0.13, x + 0.13], [v.median()] * 2, color="black", lw=1.3)
ax.set_xticks([0, 1]); ax.set_xticklabels(["IOPR levels inside\nsurgeon's extent", "Surgeon's levels\nreached by IOPR"])
ax.set_ylabel("Fraction of axial levels"); ax.set_ylim(-0.03, 1.05)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=PC[p], ms=3, label=p) for p in ("HR", "SR")] +
          [Line2D([], [], color="black", lw=1.3, label="Median")], frameon=False, loc="lower center", ncol=3,
          bbox_to_anchor=(0.5, 0.99), fontsize=5.8, columnspacing=0.8)
letter(ax, "d")

# e: where surgeons' voxels lie
ax = fig.add_subplot(gs[1, 1])
cats = [("frac_in_organA", "Inside organ A"), ("frac_in_organB", "Inside kidney"), ("reach", "Outside both,\n≤3 mm from each\n(reachable by IOPR)"),
        ("other", "Outside both,\n>3 mm from ≥1 organ")]
c2 = comp.copy()
c2["reach"] = c2.frac_outside * c2.out_frac_within_r_of_both
c2["other"] = c2.frac_outside * (1 - c2.out_frac_within_r_of_both)
colors = ["#9FB6CC", "#A9C9BC", "#2BD18F", "#E3E6EA"]
for j, plane in enumerate(("HR", "SR")):
    s = c2[c2.plane == plane]
    bottom = 0
    for (key, lab), col in zip(cats, colors):
        v = s[key].mean()
        ax.bar(j, v, bottom=bottom, color=col, width=0.62, edgecolor="white", lw=0.6, label=lab if j == 0 else None)
        if v > 0.04:
            ax.text(j, bottom + v / 2, f"{100 * v:.0f}%", ha="center", va="center", fontsize=6)
        bottom += v
ax.set_xticks([0, 1]); ax.set_xticklabels(["HR", "SR"]); ax.set_ylabel("Share of surgeon voxels (mean)"); ax.set_ylim(0, 1)
ax.set_xlim(-0.45, 2.75)
h_, l_ = ax.get_legend_handles_labels()
ax.legend(h_[::-1], l_[::-1], frameon=False, loc="center left", bbox_to_anchor=(0.6, 0.5), fontsize=5.6, handlelength=1.0)
letter(ax, "e")

# f: slice thickness strata (case level)
ax = fig.add_subplot(gs[1, 2])
iop_case = m[m.construct == "IOPR"].groupby(["plane", "stratum", "case_id"]).dice.mean()
exp_case = e.groupby(["plane", "stratum", "case_id"]).dice.mean()
k = 0; labels = []
for plane in ("HR", "SR"):
    for stv, stl in (("thin_le2.5mm", "2.0–2.5"), ("thick_5mm", "5.0")):
        for off, ser, fc in ((-0.15, exp_case, "white"), (0.15, iop_case, PC[plane])):
            v = ser.loc[(plane, stv)]
            strip(ax, k + off, v, PC[plane] if fc != "white" else LGREY, w=0.2, s=4, mean=True)
        labels.append(f"{plane}\n{stl} mm"); k += 1
ax.set_xticks(range(4)); ax.set_xticklabels(labels); ax.set_ylabel("DSC (case mean)"); ax.set_ylim(0, 0.62)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=LGREY, ms=3, label="Surgeon pairs"),
                   Line2D([], [], marker="o", ls="", color=HR, ms=3, label="IOPR–surgeon")], frameon=False, loc="upper center",
          ncol=2, bbox_to_anchor=(0.5, 1.06), columnspacing=0.6, handletextpad=0.2, fontsize=5.8)
letter(ax, "f")
sections(fig, ["What the geometric support can contain", "Where the IOPR and the surgeons differ"])
save(fig, "Fig3_validity_limits")

# =====================================================================================================
# Figure 5 — specificity of the two-organ constraint and sensitivity to displacement
# =====================================================================================================
fig = plt.figure(figsize=(W2, 116 * MM))
gs = fig.add_gridspec(2, 3, wspace=0.42, hspace=0.62, left=0.215, right=0.985, top=0.905, bottom=0.075, width_ratios=[1.1, 1, 1.05])
gsb = fig.add_gridspec(2, 3, wspace=0.36, hspace=0.62, left=0.075, right=0.985, top=0.905, bottom=0.075)
order = ["Organ-A shell (liver/spleen)", "Kidney shell", "Union of shells", "Volume-matched organ-A shell",
         "Volume-matched kidney shell", "Volume-matched nearest-organ shell"]
nice = ["Organ-A shell", "Kidney shell", "Union of shells", "Organ-A shell, equal volume", "Kidney shell, equal volume",
        "Nearest-organ shell, equal volume"]
for col, met, xl, xmax in ((0, "dice", "IOPR minus control, DSC", 0.25), (1, "nsd_2mm", "IOPR minus control, NSD (2 mm)", 0.6)):
    ax = fig.add_subplot(gs[0, col])
    ax.axhspan(2.5, 5.5, color="#F2F4F6", lw=0, zorder=0)
    for i, lab in enumerate(order):
        for j, plane in enumerate(("HR", "SR")):
            r_ = spec[(spec.plane == plane) & (spec.comparison == lab) & (spec.metric == met)]
            if not len(r_): continue
            r_ = r_.iloc[0]; y = i + (j - 0.5) * 0.34
            ax.errorbar(r_.mean_diff, y, xerr=[[r_.mean_diff - r_.ci_low], [r_.ci_high - r_.mean_diff]], fmt="o",
                        ms=3.0, color=PC[plane], elinewidth=0.9, capsize=0, label=plane if i == 0 else None)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(nice if col == 0 else [])
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_ylim(len(order) - 0.5, -0.5); ax.set_xlabel(xl); ax.set_xlim(-0.01, xmax)
    if col == 0: ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.0), handletextpad=0.1)
    letter(ax, "ab"[col], x=-0.1 if col else -0.92)
ax = fig.add_subplot(gs[0, 2])
cm = vm4.groupby(["plane", "case_id", "construct"]).dice.mean().unstack()
keys = ["VM_A", "VM_kidney", "VM_nearest", "IOPR"]; tl = ["Organ A", "Kidney", "Nearest", "IOPR"]
for j, plane in enumerate(("HR", "SR")):
    d = cm.loc[plane]; xs = np.arange(4) * 0.8 + j * 3.6
    for _, rw in d.iterrows(): ax.plot(xs[2:], [rw.VM_nearest, rw.IOPR], color=PC[plane], lw=0.35, alpha=0.4)
    for x, kk in zip(xs, keys):
        strip(ax, x, d[kk], PC[plane] if kk == "IOPR" else LGREY, w=0.22, s=3.5, alpha=0.6)
    ax.text(xs.mean(), 1.0, "Hepatorenal" if plane == "HR" else "Splenorenal", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, color=PC[plane], fontweight="bold")
ax.set_xticks(np.r_[np.arange(4) * 0.8, np.arange(4) * 0.8 + 3.6]); ax.set_xticklabels(tl * 2, rotation=45, ha="right", fontsize=6)
ax.set_ylabel("DSC, equal-volume predictions"); ax.set_ylim(-0.01, 0.48); letter(ax, "c", x=-0.24)
# d, e: exact displacement
for col, axis_, xl in ((0, "in_plane", "In-plane displacement (mm)"), (1, "craniocaudal", "Craniocaudal displacement (mm)")):
    ax = fig.add_subplot(gsb[1, col])
    for plane in ("HR", "SR"):
        base = vm4[(vm4.plane == plane) & (vm4.construct == "IOPR")].groupby("case_id").dice.mean()
        mu0, lo0, hi0 = boot(base)
        d = dx[(dx.plane == plane) & (dx.axis == axis_) & (dx.stratum == "all")].sort_values("shift_mm")
        x = np.r_[0, d.shift_mm]
        ax.fill_between(x, np.r_[lo0, d.iopr_dice_lo], np.r_[hi0, d.iopr_dice_hi], color=PC[plane], alpha=0.15, lw=0)
        ax.plot(x, np.r_[mu0, d.iopr_dice], "-o", ms=2.4, color=PC[plane], label=f"IOPR vs shifted surgeon, {plane}")
        ax.fill_between(x, np.r_[1, d.self_dice_lo], np.r_[1, d.self_dice_hi], color=PC[plane], alpha=0.1, lw=0)
        ax.plot(x, np.r_[1, d.self_dice], "--", color=PC[plane], lw=0.9, label=f"Surgeon vs own shifted copy, {plane}")
    ax.set_xlabel(xl); ax.set_xticks([0, 2, 4, 6, 8, 10]); ax.set_xlim(-0.3, 10.3); ax.set_ylim(0, 1.02)
    ax.set_ylabel("DSC (case mean, 95% CI)")
    if col == 0: ax.legend(frameon=False, fontsize=5.6, loc="upper right")
    ins = ax.inset_axes([0.5, 0.42, 0.46, 0.4]) if col == 1 else None
    if ins is not None:
        for plane in ("HR", "SR"):
            for stv, ls in (("thin_le2.5mm", "-"), ("thick_5mm", ":")):
                d = dx[(dx.plane == plane) & (dx.axis == axis_) & (dx.stratum == stv)].sort_values("shift_mm")
                b0 = vm4[(vm4.plane == plane) & (vm4.construct == "IOPR") & (vm4.stratum == stv)].groupby("case_id").dice.mean().mean()
                ins.plot(np.r_[0, d.shift_mm], np.r_[b0, d.iopr_dice], ls=ls, color=PC[plane], lw=0.9)
        ins.set_xticks([0, 5, 10]); ins.set_ylim(0, 0.34); ins.set_yticks([0, 0.1, 0.2]); ins.tick_params(labelsize=5.5, length=1.5)
        ins.set_title("IOPR, by slice spacing", fontsize=5.8, pad=2)
        ins.legend(handles=[Line2D([], [], color="0.3", lw=0.9, ls="-", label="2.0–2.5 mm"), Line2D([], [], color="0.3", lw=0.9, ls=":", label="5.0 mm")],
                   frameon=False, fontsize=5.3, loc="upper right", handlelength=1.6)
    letter(ax, "de"[col], x=-0.2)
ax = fig.add_subplot(gsb[1, 2])
items = [("Matched", "IOPR"), ("20-mm\nshift", "ctrl_translate_z+20mm_physical"), ("Wrong\nplane", "ctrl_wrong_plane_physical")]
for i, (lab, key) in enumerate(items):
    for j, plane in enumerate(("HR", "SR")):
        v = m[(m.plane == plane) & (m.construct == key)].groupby("case_id").dice.mean()
        strip(ax, i + (j - 0.5) * 0.36, v, PC[plane], w=0.26, s=4)
wv = list(wc.dice) + [0.0] * max(0, 24 - len(wc))
strip(ax, 3, wv, GREY, w=0.3, s=5)
ax.set_xticks(range(4)); ax.set_xticklabels([i[0] for i in items] + ["Wrong\ncase"])
ax.set_ylabel("IOPR–surgeon DSC (case mean)"); ax.set_ylim(-0.01, 0.48); letter(ax, "f", x=-0.2)
sections(fig, ["Two organs versus one: paired examination-level comparisons", "Sensitivity to displacement and distant controls"])
save(fig, "Fig5_specificity")
print("figures written")

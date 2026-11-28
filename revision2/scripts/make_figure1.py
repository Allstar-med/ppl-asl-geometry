"""Fig. 1 built entirely from one real examination (amos_0237, hepatorenal region; 2.0-mm slices).
a CT with reference organ masks; b physical distance fields; c IOPR (r = 3 mm); d IOPR with three surgeons;
e distance profile across the interface; f annotated area per axial level.
python -I make_figure1.py --repo REPO --amos AMOS --out PREFIX
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import npio
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7,
    "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})
EXP = {"A": "#F0A202", "B": "#3FA7D6", "C": "#E05297"}; IOPR_C = "#2BD18F"; LIV = "#8FB3D9"; KID = "#A99BD1"
UP = 8
p = argparse.ArgumentParser(); p.add_argument("--repo"); p.add_argument("--amos"); p.add_argument("--out")
p.add_argument("--case", default="amos_0237")
p.add_argument("--vm", required=True, help="case_level_volume_matched.csv (evaluable annotations are counted from it)")
a = p.parse_args()
repo, amos, case = Path(a.repo), Path(a.amos), a.case
sys.path.insert(0, str(repo / "src")); from iopr.core import physical_iopr
lab, aff = npio.read_nifti(amos / "labelsTr" / f"{case}.nii.gz"); ct, _ = npio.read_nifti(amos / "imagesTr" / f"{case}.nii.gz")
sp = npio.spacing_zyx_from_aff(aff); full = lab.shape
idx = np.argwhere(np.isin(lab, [6, 2])); mg = np.ceil(30 / np.array(sp)).astype(int)
lo = np.maximum(idx.min(0) - mg, 0); hi = np.minimum(idx.max(0) + mg + 1, full); c3 = tuple(slice(l, h) for l, h in zip(lo, hi))
labc = lab[c3]; ctc = ct[c3].astype(np.float32); del lab, ct
A, B = labc == 6, labc == 2
em = pd.read_csv(repo / "expert_annotations" / "manifest.csv"); em = em[(em.status == "available") & (em.case_id == case)]
ex = {}
for _, r in em.iterrows():
    nm = npio.split_planes(r.segment_names)[0]
    try: m = npio.load_segment_on_ref(repo / r.file, nm, full, aff)[c3]
    except KeyError: continue
    if m.any(): ex[r.annotation_set] = m
iopr = physical_iopr(A, B, sp, 3.0)
dA = ndimage.distance_transform_edt(~A, sampling=sp); dB = ndimage.distance_transform_edt(~B, sampling=sp)
z = int(np.argmax(iopr.sum((1, 2)) + 0.01 * np.any(np.stack(list(ex.values())), 0).sum((1, 2))))
flip = aff[0, 0] < 0; f = (lambda m: m[:, ::-1]) if flip else (lambda m: m); sl = lambda v: f(v[z])
win = lambda x: np.clip((x + 160) / 400, 0, 1)
# overview window
both = sl(A) | sl(B); ii = np.argwhere(both); m15 = int(15 / sp[1])
y0, x0 = np.maximum(ii.min(0) - m15, 0); y1, x1 = np.minimum(ii.max(0) + m15, both.shape)
n = max(y1 - y0, x1 - x0); y0 = max(0, min(y0, both.shape[0] - n)); x0 = max(0, min(x0, both.shape[1] - n)); y1, x1 = y0 + n, x0 + n
# zoom window around IOPR + experts
u = sl(iopr) | np.any(np.stack([sl(v) for v in ex.values()]), 0); jj = np.argwhere(u); m6 = int(6 / sp[1])
zy0, zx0 = jj.min(0) - m6; zy1, zx1 = jj.max(0) + m6; nz = max(zy1 - zy0, zx1 - zx0)
cy, cx = (zy0 + zy1) // 2, (zx0 + zx1) // 2; zy0, zx0 = cy - nz // 2, cx - nz // 2; zy1, zx1 = zy0 + nz, zx0 + nz
zc = lambda m: m[zy0:zy1, zx0:zx1]; kron = lambda m: np.kron(m.astype(np.uint8), np.ones((UP, UP), np.uint8))
asp = 1.0
W = 7.09; fig = plt.figure(figsize=(W, 6.3))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.8], hspace=0.5, wspace=0.08, left=0.02, right=0.985, top=0.705, bottom=0.075)
def clean(ax):
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
def letter(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")
def bar(ax, npx, mm, px_mm):
    L = mm / px_mm; ax.plot([0.06 * npx, 0.06 * npx + L], [0.93 * npx] * 2, color="white", lw=1.5, solid_capstyle="butt")
    ax.text(0.06 * npx + L / 2, 0.9 * npx, f"{mm} mm", color="white", ha="center", va="bottom", fontsize=6)
# a
ax = fig.add_subplot(gs[0, 0]); oc = lambda m: m[y0:y1, x0:x1]
ax.imshow(win(oc(sl(ctc))), cmap="gray", interpolation="nearest")
for m, c in ((sl(A), LIV), (sl(B), KID)):
    rgba = np.zeros(oc(m).shape + (4,)); rgba[oc(m)] = matplotlib.colors.to_rgba(c, 0.38); ax.imshow(rgba)
    ax.contour(oc(m), [0.5], colors=c, linewidths=0.6)
ax.add_patch(Rectangle((zx0 - x0 - .5, zy0 - y0 - .5), nz, nz, fill=False, ec="white", lw=0.7, ls=(0, (3, 2))))
for m, t in ((sl(A), "Liver"), (sl(B), "Right\nkidney")):
    cyy, cxx = ndimage.center_of_mass(oc(m)); ax.text(cxx, cyy, t, color="white", fontsize=6.3, ha="center", va="center")
ax.text(0.04, 0.5, "R", transform=ax.transAxes, color="white", fontsize=6.5, fontweight="bold", va="center")
ax.text(0.96, 0.5, "L", transform=ax.transAxes, color="white", fontsize=6.5, fontweight="bold", va="center", ha="right")
bar(ax, n, 20, sp[2]); clean(ax); letter(ax, "c")
# zoom background
bg = win(ndimage.zoom(zc(sl(ctc)), UP, order=0)); N = bg.shape[0]
def zoombase(ax):
    ax.imshow(bg, cmap="gray", interpolation="none")
    for m, c in ((sl(A), LIV), (sl(B), KID)): ax.contour(kron(zc(m)), [0.5], colors=c, linewidths=0.7)
# b distance fields (continuous: trilinear sampling of the physical EDT)
ax = fig.add_subplot(gs[0, 1]); zoombase(ax)
for d, c in ((sl(dA), LIV), (sl(dB), KID)):
    dz = ndimage.zoom(zc(d), UP, order=1)
    ax.contour(dz, [1, 2, 4, 5], colors=c, linewidths=0.35, alpha=0.9)
    ax.contour(dz, [3], colors=c, linewidths=1.0)
bar(ax, N, 5, sp[2] / UP); clean(ax); letter(ax, "d")
# c IOPR
ax = fig.add_subplot(gs[0, 2]); zoombase(ax)
rg = np.zeros((N, N, 4)); rg[kron(zc(sl(iopr))).astype(bool)] = matplotlib.colors.to_rgba(IOPR_C, 0.8); ax.imshow(rg, interpolation="none")
bar(ax, N, 5, sp[2] / UP); clean(ax); letter(ax, "e")
# d experts
ax = fig.add_subplot(gs[0, 3]); zoombase(ax); ax.imshow(rg, interpolation="none")
for k in sorted(ex):
    if zc(sl(ex[k])).any(): ax.contour(kron(zc(sl(ex[k]))), [0.5], colors=EXP[k], linewidths=0.85)
bar(ax, N, 5, sp[2] / UP); clean(ax); letter(ax, "f")
h = [Patch(fc=IOPR_C, label="IOPR, r = 3 mm")] + [Line2D([], [], color=EXP[k], lw=1, label=f"Surgeon {k}") for k in "ABC"] + \
    [Line2D([], [], color=LIV, lw=1, label="Liver mask"), Line2D([], [], color=KID, lw=1, label="Kidney mask")]
fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.385), handlelength=1.4, columnspacing=1.4)
# e profile along liver-centroid -> kidney-centroid direction through the IOPR centroid on this slice
ax = fig.add_axes([0.075, 0.06, 0.40, 0.25])
cA = np.array(ndimage.center_of_mass(sl(A))); cB = np.array(ndimage.center_of_mass(sl(B))); c0 = np.array(ndimage.center_of_mass(sl(iopr)))
v = (cB - cA) / np.linalg.norm(cB - cA); s_mm = np.arange(-15, 15.01, 0.05); pts = c0[:, None] + v[:, None] * s_mm / sp[1]
pa = ndimage.map_coordinates(sl(dA), pts, order=1); pb = ndimage.map_coordinates(sl(dB), pts, order=1)
ina = ndimage.map_coordinates(sl(A).astype(float), pts, order=0) > 0.5; inb = ndimage.map_coordinates(sl(B).astype(float), pts, order=0) > 0.5
ok = (pa <= 3) & (pb <= 3) & ~ina & ~inb
ax.fill_between(s_mm, 0, 12, where=ina, color=LIV, alpha=0.25, lw=0); ax.fill_between(s_mm, 0, 12, where=inb, color=KID, alpha=0.3, lw=0)
ax.fill_between(s_mm, 0, 12, where=ok, color=IOPR_C, alpha=0.55, lw=0)
ax.plot(s_mm, pa, color="#3F6E9E", lw=1.1, label=r"$d_\mathrm{liver}$"); ax.plot(s_mm, pb, color="#7B6BB0", lw=1.1, label=r"$d_\mathrm{kidney}$")
ax.axhline(3, color="0.3", lw=0.6, ls=(0, (3, 2))); ax.text(14.8, 3.25, "r = 3 mm", ha="right", fontsize=6, color="0.3")
for k in sorted(ex):
    e_ = ndimage.map_coordinates(sl(ex[k]).astype(float), pts, order=0) > 0.5
    if e_.any(): ax.plot(s_mm[e_], np.full(e_.sum(), 11 - 0.7 * "ABC".index(k)), "|", color=EXP[k], ms=3.5, mew=0.8)
ax.text(-14.6, 10.3, "surgeon\nmasks", fontsize=5.8, color="0.25", va="center")
ax.text(-13.5, 7.4, r"$d_\mathrm{kidney}$", color="#7B6BB0", fontsize=6.5); ax.text(9.5, 7.4, r"$d_\mathrm{liver}$", color="#3F6E9E", fontsize=6.5)
ax.text(-10, 0.4, "liver", color="#3F6E9E", fontsize=6, ha="center", va="bottom"); ax.text(9, 0.4, "kidney", color="#6B5AA6", fontsize=6, ha="center", va="bottom")
ax.set_xlim(-15, 15); ax.set_ylim(0, 12.5); ax.set_xlabel("Position across the interface (mm)"); ax.set_ylabel("Distance to organ (mm)")
ax.text(-0.13, 1.02, "g", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
# f area per axial level
ax = fig.add_axes([0.585, 0.06, 0.40, 0.25]); zmm = (np.arange(A.shape[0]) - z) * sp[0] * (1 if aff[2, 2] > 0 else -1)
px = sp[1] * sp[2]
ax.fill_between(zmm, 0, iopr.sum((1, 2)) * px, color=IOPR_C, alpha=0.6, lw=0, label="IOPR", step="mid")
for k in sorted(ex): ax.step(zmm, ex[k].sum((1, 2)) * px, where="mid", color=EXP[k], lw=0.9, label=f"Surgeon {k}")
both_l = A.any((1, 2)) & B.any((1, 2)); zz = zmm[both_l]
top = max(iopr.sum((1, 2)).max(), max(v.sum((1, 2)).max() for v in ex.values())) * px * 1.12
ax.plot([zz.min(), zz.max()], [top, top], color="0.45", lw=1.6, solid_capstyle="butt")
ax.text(zz.min(), top * 1.03, "levels containing both organs", ha="left", va="bottom", fontsize=5.8, color="0.35")
ax.set_xlabel("Caudal  ←  position (mm)  →  cranial", labelpad=2); ax.set_ylabel("Annotated area per level (mm²)")
ax.set_ylim(0, top * 1.12); ax.set_xlim(zz.min() - 10, zz.max() + 10)
ax.text(-0.13, 1.02, "h", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")

# ======================= a: workflow (real data thumbnails) and b: cohort =======================
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
bgax = fig.add_axes([0, 0, 1, 1], zorder=-5); bgax.set_axis_off(); bgax.set_xlim(0, 1); bgax.set_ylim(0, 1)
TINT, HEAD = "#EEF3F7", "#24445C"
y0b, y1b = 0.755, 0.975
bgax.add_patch(FancyBboxPatch((0.012, y0b), 0.715, y1b - y0b, boxstyle="round,pad=0,rounding_size=0.012", fc="none", ec="#B9C3CD", lw=0.6))
bgax.add_patch(FancyBboxPatch((0.742, y0b), 0.246, y1b - y0b, boxstyle="round,pad=0,rounding_size=0.012", fc="none", ec="#B9C3CD", lw=0.6))
fig.text(0.004, 0.978, "a", fontsize=8, fontweight="bold", va="bottom"); fig.text(0.733, 0.978, "b", fontsize=8, fontweight="bold", va="bottom")
stages = ["CT", "Organ masks", "Distance fields", "IOPR (r = 3 mm)", "Three surgeons"]
bw, gap, xs0 = 0.118, 0.0235, 0.024
def stage_ax(i):
    x = xs0 + i * (bw + gap)
    bgax.add_patch(FancyBboxPatch((x, 0.79), bw, 0.17, boxstyle="round,pad=0,rounding_size=0.008", fc="white", ec="#C9D3DC", lw=0.5))
    bgax.add_patch(FancyBboxPatch((x, 0.935), bw, 0.025, boxstyle="round,pad=0,rounding_size=0.008", fc=HEAD, ec="none"))
    fig.text(x + bw / 2, 0.9475, stages[i], ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
    if i < len(stages) - 1:
        bgax.add_patch(FancyArrowPatch((x + bw + 0.003, 0.865), (x + bw + gap - 0.003, 0.865), arrowstyle="-|>", mutation_scale=7, color=HEAD, lw=0.8))
    return fig.add_axes([x + 0.006, 0.797, bw - 0.012, 0.132])
thumb = lambda m: m[y0:y1, x0:x1]
ax = stage_ax(0); ax.imshow(win(thumb(sl(ctc))), cmap="gray", interpolation="nearest"); clean(ax)
ax = stage_ax(1); ax.imshow(win(thumb(sl(ctc))), cmap="gray", interpolation="nearest")
for m, c in ((sl(A), LIV), (sl(B), KID)):
    rgba = np.zeros(thumb(m).shape + (4,)); rgba[thumb(m)] = matplotlib.colors.to_rgba(c, 0.55); ax.imshow(rgba, interpolation="nearest")
clean(ax)
ax = stage_ax(2); dmin = np.minimum(sl(dA), sl(dB)); dm = np.ma.masked_where(sl(A) | sl(B), dmin)
ax.imshow(win(thumb(sl(ctc))), cmap="gray", interpolation="nearest"); ax.imshow(np.clip(thumb(dm), 0, 20), cmap="viridis_r", alpha=0.85, interpolation="nearest")
for m in (sl(A), sl(B)): ax.contour(thumb(m), [0.5], colors="white", linewidths=0.4)
ax.text(0.97, 0.96, "0 to \u226520 mm", transform=ax.transAxes, ha="right", va="top", fontsize=5, color="white")
clean(ax)
ax = stage_ax(3); zoombase(ax); ax.imshow(rg, interpolation="none"); clean(ax)
ax = stage_ax(4); zoombase(ax); ax.imshow(rg, interpolation="none")
for k in sorted(ex):
    if zc(sl(ex[k])).any(): ax.contour(kron(zc(sl(ex[k]))), [0.5], colors=EXP[k], linewidths=0.6)
clean(ax)
fig.text(0.37, 0.772, "Agreement: DSC, NSD (2 mm), ASSD, HD95, axial-level overlap.  Controls: single-organ, equal-volume, "
         "displacement, wrong plane, wrong case", ha="center", va="center", fontsize=5.5, color="#33475B")
# b: cohort
_cs = pd.read_csv(a.vm).drop_duplicates("case_id").stratum.value_counts(); _nthick, _nthin = int(_cs.get("thick_5mm", 0)), int(_cs.get("thin_le2.5mm", 0))
axd = fig.add_axes([0.748, 0.85, 0.095, 0.115])
axd.pie([_nthick, _nthin], colors=["#5B7FA3", "#C98B5A"], startangle=90, counterclock=False, wedgeprops=dict(width=0.38, edgecolor="white", lw=0.8))
axd.text(0, 0.06, str(_nthick + _nthin), ha="center", va="center", fontsize=8, fontweight="bold", color="#24445C"); axd.text(0, -0.28, "CT", ha="center", va="center", fontsize=5.8, color="#24445C")
axd.set_aspect("equal")
fig.text(0.85, 0.935, f"5.0-mm slices, n = {_nthick}", fontsize=5.8, color="#5B7FA3", va="center")
fig.text(0.85, 0.91, f"2.0–2.5-mm slices, n = {_nthin}", fontsize=5.8, color="#A86A3A", va="center")
fig.text(0.85, 0.885, "AMOS public dataset", fontsize=5.8, color="0.35", va="center")
_c = pd.read_csv(a.vm); _c = _c[_c.construct == "IOPR"].groupby(["plane", "annotator"]).size()
_cnt = {pl: " / ".join(str(int(_c.get((pl, k), 0))) for k in "ABC") for pl in ("HR", "SR")}
for yy, t in ((0.835, "Evaluable annotations"), (0.81, "Surgeons A / B / C"), (0.785, "HR  " + _cnt["HR"]), (0.762, "SR  " + _cnt["SR"])):
    fig.text(0.865, yy, t, ha="center", va="center", fontsize=5.8 if yy > 0.8 else 6.2, color="0.3" if yy > 0.8 else ("#24445C" if "HR" in t else "#3A8F8C"), fontweight="normal" if yy > 0.8 else "bold")
for ext in ("pdf", "png", "tif"):
    kw = {"dpi": 600} if ext != "pdf" else {}
    if ext == "tif": kw["pil_kwargs"] = {"compression": "tiff_lzw"}
    fig.savefig(f"{a.out}.{ext}", **kw)
print("z", z, "sp", sp, {k: int(v.sum()) for k, v in ex.items()}, int(iopr.sum()))

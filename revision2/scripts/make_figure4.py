"""Fig. 4: real-CT overlays of three surgeons' annotations and the IOPR.
Per row: small axial overview (organ labels, orientation, box) + large magnified view.
CT is displayed at native pixel resolution; masks are drawn at exact voxel boundaries (no smoothing).
python -I make_figure4.py --repo REPO --amos AMOS --out PREFIX
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import npio

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})
EXP = {"A": "#F0A202", "B": "#3FA7D6", "C": "#E05297"}
IOPR_C = "#2BD18F"
ORG = {"HR": (6, 2, "Liver", "R kidney"), "SR": (1, 3, "Spleen", "L kidney")}
UP = 6  # display upsampling of the magnified view


def window(a, lo=-160, hi=240):
    return np.clip((a - lo) / (hi - lo), 0, 1)


def edges(mask, up):
    """Exact voxel-boundary contour: upsample by nearest neighbour, contour at 0.5."""
    return np.kron(mask.astype(np.uint8), np.ones((up, up), np.uint8))


def scalebar(ax, w, h, px_mm, mm, pad=0.06):
    n = mm / px_mm
    x0, y0 = w * pad, h * (1 - pad)
    ax.plot([x0, x0 + n], [y0, y0], color="white", lw=1.6, solid_capstyle="butt")
    ax.text(x0 + n / 2, y0 - h * 0.03, f"{mm:g} mm", color="white", ha="center", va="bottom", fontsize=6)


def square(y0, y1, x0, x1, shape):
    """Expand a box to a square (in voxels; in-plane spacing is isotropic) within image bounds."""
    h, w = y1 - y0, x1 - x0
    n = max(h, w)
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    y0 = int(round(cy - n / 2)); x0 = int(round(cx - n / 2))
    y0 = min(max(y0, 0), shape[0] - n); x0 = min(max(x0, 0), shape[1] - n)
    return y0, y0 + n, x0, x0 + n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True); p.add_argument("--amos", required=True); p.add_argument("--out", required=True)
    p.add_argument("--panel", action="append",
                   default=None, help="case:PLANE:label")
    a = p.parse_args()
    panels = a.panel or ["amos_0237:HR:Median HR case", "amos_0038:SR:Median SR case", "amos_0214:HR:Failure case, empty IOPR"]
    repo, amos = Path(a.repo), Path(a.amos)
    sys.path.insert(0, str(repo / "src"))
    from iopr.core import physical_iopr, dice
    em = pd.read_csv(repo / "expert_annotations" / "manifest.csv"); em = em[em.status == "available"]
    excl = {("B", "amos_0297", "HR"), ("B", "amos_0297", "SR"), ("C", "amos_0043", "HR")}

    W = 7.09  # 180 mm
    fig = plt.figure(figsize=(W, 2.55 * len(panels) + 0.3))
    gs = fig.add_gridspec(len(panels), 3, width_ratios=[1, 1, 1], wspace=0.05, hspace=0.2,
                          left=0.035, right=0.995, top=0.965, bottom=0.05)
    for i, spec in enumerate(panels):
        case, plane, label = spec.split(":", 2)
        lab, aff = npio.read_nifti(amos / "labelsTr" / f"{case}.nii.gz")
        ct, _ = npio.read_nifti(amos / "imagesTr" / f"{case}.nii.gz")
        sp = npio.spacing_zyx_from_aff(aff)
        la, lb, na, nb = ORG[plane]
        full = lab.shape
        idx_ = np.argwhere(np.isin(lab, [la, lb])); mg_ = np.ceil(30.0 / np.array(sp)).astype(int)
        lo_ = np.maximum(idx_.min(0) - mg_, 0); hi_ = np.minimum(idx_.max(0) + mg_ + 1, full)
        crop3 = tuple(slice(l_, h_) for l_, h_ in zip(lo_, hi_))
        lab = np.ascontiguousarray(lab[crop3]); ct = np.ascontiguousarray(ct[crop3]).astype(np.float32)
        A, B = lab == la, lab == lb
        experts = {}
        for _, r in em[em.case_id == case].iterrows():
            if (r.annotation_set, case, plane) in excl:
                continue
            nm = npio.split_planes(r.segment_names)[0 if plane == "HR" else 1]
            try:
                ex = npio.load_segment_on_ref(repo / r.file, nm, full, aff)[crop3]
            except KeyError:
                continue
            if ex.any():
                experts[r.annotation_set] = np.ascontiguousarray(ex)
        iopr = physical_iopr(A, B, sp, 3.0)
        dsc = {k: dice(iopr, v) for k, v in experts.items()}
        union = np.any(np.stack(list(experts.values())), axis=0)
        z = int(np.argmax(union.sum(axis=(1, 2))))
        flip = aff[0, 0] < 0  # radiological display: patient right on image left
        f = (lambda m: m[:, ::-1]) if flip else (lambda m: m)
        sl = lambda v: f(v[z])

        # ---------- overview: crop to both organs + 15 mm ----------
        both = sl(A) | sl(B) | sl(union)
        idx = np.argwhere(both); mg = int(np.ceil(15 / sp[1]))
        y0, x0 = np.maximum(idx.min(0) - mg, 0); y1, x1 = np.minimum(idx.max(0) + mg + 1, both.shape)
        y0, y1, x0, x1 = square(y0, y1, x0, x1, both.shape)
        ov = gs[i, 0].subgridspec(1, 1)
        ax0 = fig.add_subplot(ov[0])
        crop = lambda m: m[y0:y1, x0:x1]
        ax0.imshow(window(crop(sl(ct))), cmap="gray", interpolation="nearest", aspect=sp[1] / sp[2])
        for m, col in ((sl(A), "white"), (sl(B), "white")):
            ax0.contour(crop(m), [0.5], colors=col, linewidths=0.45, alpha=0.75)
        ax0.contour(crop(sl(union)), [0.5], colors="#FFD54F", linewidths=0.7)
        for m, nm in ((sl(A), na), (sl(B), nb)):
            if crop(m).any():
                cy, cx = ndimage.center_of_mass(crop(m))
                ax0.text(cx, cy, nm, color="white", fontsize=6.2, ha="center", va="center",
                         bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.45))
        # magnified window on the same slice
        zl = np.argwhere(sl(union) | sl(iopr)); zm = int(np.ceil(7 / sp[1]))
        my0, mx0 = np.maximum(zl.min(0) - zm, 0); my1, mx1 = np.minimum(zl.max(0) + zm + 1, both.shape)
        my0, my1, mx0, mx1 = square(my0, my1, mx0, mx1, both.shape)
        ax0.add_patch(Rectangle((mx0 - x0 - 0.5, my0 - y0 - 0.5), mx1 - mx0, my1 - my0, fill=False, ec="white",
                                lw=0.8, ls=(0, (3, 2))))
        H, Wd = crop(sl(ct)).shape
        ax0.text(0.03, 0.5, "R", transform=ax0.transAxes, color="white", fontsize=7, fontweight="bold", va="center")
        ax0.text(0.97, 0.5, "L", transform=ax0.transAxes, color="white", fontsize=7, fontweight="bold", va="center",
                 ha="right")
        scalebar(ax0, Wd, H, sp[2], 20)
        ax0.set_xticks([]); ax0.set_yticks([])
        for s_ in ax0.spines.values():
            s_.set_visible(False)
        ax0.text(-0.03, 1.115, chr(97 + i), transform=ax0.transAxes, fontsize=8, fontweight="bold", va="top", ha="right")
        ax0.set_title(f"{label} ({case})", loc="left", fontsize=7, pad=3)

        # ---------- magnified ----------
        ax1 = fig.add_subplot(gs[i, 1])
        mc = lambda m: m[my0:my1, mx0:mx1]
        ctm = ndimage.zoom(mc(sl(ct)).astype(np.float32), UP, order=0)
        ax1.imshow(window(ctm), cmap="gray", interpolation="none", aspect=sp[1] / sp[2])
        for m in (sl(A), sl(B)):
            if mc(m).any():
                ax1.contour(edges(mc(m), UP), [0.5], colors="white", linewidths=0.5, alpha=0.7)
        if mc(sl(iopr)).any():
            fill = np.zeros(ctm.shape + (4,)); fill[edges(mc(sl(iopr)), UP).astype(bool)] = matplotlib.colors.to_rgba(IOPR_C, 0.72)
            ax1.imshow(fill, interpolation="none", aspect=sp[1] / sp[2])
        for k in sorted(experts):
            m = mc(sl(experts[k]))
            if m.any():
                ax1.contour(edges(m, UP), [0.5], colors=EXP[k], linewidths=0.9)
        Hm, Wm = ctm.shape
        scalebar(ax1, Wm, Hm, sp[2] / UP, 5 if (mx1 - mx0) * sp[2] < 45 else 10)
        ax1.set_xticks([]); ax1.set_yticks([])
        for s_ in ax1.spines.values():
            s_.set_edgecolor("white"); s_.set_linewidth(0.8); s_.set_linestyle((0, (3, 2)))
        txt = ", ".join(f"{k} {v:.2f}" for k, v in sorted(dsc.items()))
        ax1.set_title(f"Magnified axial; volume DSC {txt}", loc="left", fontsize=7, pad=3)
        if not iopr.any():
            gap = float(ndimage.distance_transform_edt(~B, sampling=sp)[A].min())
            ax1.text(0.98, 0.04, f"IOPR empty in the whole volume:\nminimum interorgan distance {gap:.1f} mm > 2r",
                     transform=ax1.transAxes,
                     color="white", fontsize=6, ha="right", va="bottom",
                     bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.5))
        # ---------- coronal: plane (constant y) with most expert voxels ----------
        ax2 = fig.add_subplot(gs[i, 2])
        # coronal plane where the most surgeons are present, ties broken by total annotated voxels
        pres = np.stack([v.any(axis=(0, 2)) for v in experts.values()]).sum(0)
        yc = int(np.lexsort((union.sum(axis=(0, 2)), pres))[-1])
        cor = lambda v: f(v[:, yc, :])[::-1] if aff[2, 2] > 0 else f(v[:, yc, :])  # superior at top
        cu = cor(union) | cor(iopr)
        idc = np.argwhere(cu); mz = int(np.ceil(15 / sp[0])); mxx = int(np.ceil(15 / sp[2]))
        cz0, cx0 = np.maximum(idc.min(0) - [mz, mxx], 0); cz1, cx1 = np.minimum(idc.max(0) + [mz + 1, mxx + 1], cu.shape)
        # square in millimetres
        hmm, wmm = (cz1 - cz0) * sp[0], (cx1 - cx0) * sp[2]
        if hmm < wmm:
            add = int(np.ceil((wmm - hmm) / sp[0] / 2)); cz0 = max(cz0 - add, 0); cz1 = min(cz1 + add, cu.shape[0])
        else:
            add = int(np.ceil((hmm - wmm) / sp[2] / 2)); cx0 = max(cx0 - add, 0); cx1 = min(cx1 + add, cu.shape[1])
        cc = lambda v: v[cz0:cz1, cx0:cx1]
        uz = max(1, int(round(UP * sp[0] / sp[2]))) if sp[0] > sp[2] else UP
        ctc = ndimage.zoom(cc(cor(ct)).astype(np.float32), (uz, UP), order=0)
        ext = None
        ax2.imshow(window(ctc), cmap="gray", interpolation="none", aspect=(sp[0] / uz) / (sp[2] / UP))
        up2 = lambda mk: np.kron(mk.astype(np.uint8), np.ones((uz, UP), np.uint8))
        for mk in (cor(A), cor(B)):
            if cc(mk).any():
                ax2.contour(up2(cc(mk)), [0.5], colors="white", linewidths=0.5, alpha=0.7)
        if cc(cor(iopr)).any():
            fl = np.zeros(ctc.shape + (4,)); fl[up2(cc(cor(iopr))).astype(bool)] = matplotlib.colors.to_rgba(IOPR_C, 0.72)
            ax2.imshow(fl, interpolation="none", aspect=(sp[0] / uz) / (sp[2] / UP))
        for k in sorted(experts):
            mk = cc(cor(experts[k]))
            if mk.any():
                ax2.contour(up2(mk), [0.5], colors=EXP[k], linewidths=0.9)
        Hc, Wc = ctc.shape
        scalebar(ax2, Wc, Hc, sp[2] / UP, 10)
        ax2.text(0.97, 0.96, "S", transform=ax2.transAxes, color="white", fontsize=7, fontweight="bold", ha="right", va="top")
        ax2.text(0.97, 0.04, "I", transform=ax2.transAxes, color="white", fontsize=7, fontweight="bold", ha="right", va="bottom")
        ax2.set_xticks([]); ax2.set_yticks([])
        for s_ in ax2.spines.values():
            s_.set_visible(False)
        ax2.set_title(f"Coronal; {sp[0]:.1f}-mm slices", loc="left", fontsize=7, pad=3)
        print(spec, "z", z, "y", yc, {k: round(v, 3) for k, v in dsc.items()}, flush=True)
        del lab, ct, A, B, experts, iopr, union
        import gc; gc.collect()

    handles = [Patch(facecolor=IOPR_C, alpha=0.62, label="IOPR (r = 3 mm)")]
    handles += [Line2D([], [], color=c, lw=1.4, label=f"Surgeon {k}") for k, c in EXP.items()]
    handles += [Line2D([], [], color="#FFD54F", lw=1.0, label="Union of surgeons (overview)"),
                Line2D([], [], color="#9E9E9E", lw=0.8, label="AMOS organ outline")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=6.3,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.2)
    fig.savefig(f"{a.out}.pdf"); fig.savefig(f"{a.out}.png", dpi=600); fig.savefig(f"{a.out}.tif", dpi=600,
                                                                                   pil_kwargs={"compression": "tiff_lzw"})


if __name__ == "__main__":
    main()

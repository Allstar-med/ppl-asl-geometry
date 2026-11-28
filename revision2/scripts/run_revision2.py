"""Supplementary analyses for the IOPR study.

  - single-organ controls and graded 2-10 mm translations (6 directions);
  - 20-mm translation and wrong-plane controls with the physical-space operator;
  - axial-level (occupied-slice) overlap for IOPR vs expert, with a trivial
    "both-organs-present" slice baseline;
  - all summaries stratified by through-plane spacing (5.0 mm vs <=2.5 mm);
  - expert-expert metrics stratified the same way, and an expert-self-translation
    curve (displacement sensitivity of a thin region).

Usage (from the repository root, after reconcile_geometry.py):
  python /path/to/run_revision2.py --repo . \
      --manifest manifest_reconciled.csv --out results_rev2 [--radius 3] [--nsd]

Outputs (CSV): matched_and_controls.csv, translation.csv, expert_pairs.csv,
summary_matched.csv, summary_translation.csv, summary_expert_pairs.csv
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

SHIFTS_MM = (2.0, 4.0, 6.0, 8.0, 10.0, 20.0)
DIRECTIONS = [(ax, sgn) for ax in (0, 1, 2) for sgn in (+1, -1)]  # z,y,x  +/-
AXIS_NAME = {0: "z", 1: "y", 2: "x"}
THICK_THRESHOLD_MM = 3.0


def stratum(spacing_z: float) -> str:
    return "thick_5mm" if spacing_z >= THICK_THRESHOLD_MM else "thin_le2.5mm"


def both_organ_slices(a: np.ndarray, b: np.ndarray, axis: int = 0) -> np.ndarray:
    """Trivial axial baseline: every slice containing both organs (as a 3D slab mask)."""
    red = tuple(i for i in range(3) if i != axis)
    occ = np.any(a, axis=red) & np.any(b, axis=red)
    shape = [1, 1, 1]
    shape[axis] = -1
    return np.broadcast_to(occ.reshape(shape), a.shape)


def shift_mask(mask, spacing, shift_mm, axis):
    """Signed integer-voxel shift; returns (mask, applied_mm)."""
    vox = int(round(shift_mm / spacing[axis]))
    out = np.zeros_like(mask, dtype=bool)
    n = mask.shape[axis]
    if abs(vox) < n:
        src = [slice(None)] * 3
        dst = [slice(None)] * 3
        if vox >= 0:
            src[axis], dst[axis] = slice(0, n - vox), slice(vox, n)
        else:
            src[axis], dst[axis] = slice(-vox, n), slice(0, n + vox)
        out[tuple(dst)] = mask[tuple(src)]
    return out, vox * spacing[axis]


def constructs(organ_a, organ_b, spacing, r):
    """IOPR and single-organ controls from one pair of EDTs."""
    d_a = ndimage.distance_transform_edt(~organ_a, sampling=spacing) if organ_a.any() else np.full(organ_a.shape, np.inf)
    d_b = ndimage.distance_transform_edt(~organ_b, sampling=spacing) if organ_b.any() else np.full(organ_b.shape, np.inf)
    outside = ~organ_a & ~organ_b
    near_a = (d_a <= r) & outside
    near_b = (d_b <= r) & outside
    return {
        "IOPR": near_a & near_b,
        "single_organ_A_shell": near_a,          # liver (HR) / spleen (SR)
        "single_organ_B_shell": near_b,          # right / left kidney
        "either_organ_shell": near_a | near_b,   # union, proximity to any organ
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, help="ppl-asl-geometry root")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", default="results_rev2")
    p.add_argument("--radius", type=float, default=3.0)
    p.add_argument("--nsd", action="store_true", help="also NSD@2mm for translations (slow)")
    p.add_argument("--cases", nargs="*", help="optional subset of case_ids")
    a = p.parse_args()

    sys.path.insert(0, str(Path(a.repo).resolve() / "src"))
    from iopr.analysis import load_row_masks, evaluate_masks  # noqa: E402
    from iopr.core import dice, normalized_surface_dice, occupied_slice_overlap  # noqa: E402

    man_path = Path(a.manifest).resolve()
    man = pd.read_csv(man_path)
    if a.cases:
        man = man[man.case_id.isin(a.cases)]
    base = man_path.parent
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    matched, trans, pairs = [], [], []

    for case_id, cgrp in man.groupby("case_id", sort=True):
      case_cache = {}  # plane -> (iopr, experts, spacing) for the wrong-plane control
      for plane, grp in cgrp.groupby("plane", sort=True):
        experts, organs, spacing = {}, None, None
        for _, row in grp.iterrows():
            try:
                oa, ob, ex, sp = load_row_masks(row, base)
            except Exception as exc:  # recorded, never silently dropped
                matched.append(dict(case_id=case_id, plane=plane, annotator=row.annotator,
                                    construct="QC", included=False, reason=str(exc)))
                continue
            if not oa.any() or not ob.any():
                matched.append(dict(case_id=case_id, plane=plane, annotator=row.annotator,
                                    construct="QC", included=False, reason="empty organ mask"))
                continue
            if not ex.any():
                matched.append(dict(case_id=case_id, plane=plane, annotator=row.annotator,
                                    construct="QC", included=False, reason="empty expert mask"))
                continue
            experts[row.annotator] = ex
            organs, spacing = (oa, ob), sp
        if organs is None:
            continue

        sp = tuple(float(s) for s in spacing)
        strat = stratum(sp[0])
        common = dict(case_id=case_id, plane=plane, spacing_z_mm=sp[0], stratum=strat)
        cons = constructs(*organs, sp, a.radius)
        cons["both_organ_slices_baseline"] = both_organ_slices(*organs)
        iopr = cons["IOPR"]

        for ann, ex in experts.items():
            # matched IOPR + single-organ + trivial-slab constructs
            for name, pred in cons.items():
                row = dict(common, annotator=ann, construct=name, included=True, reason="",
                           pred_voxels=int(pred.sum()), iopr_empty=not iopr.any())
                if name == "both_organ_slices_baseline":
                    # a slab of whole slices: only the axial metric is meaningful
                    row.update(dice=dice(pred, ex),
                               occupied_slice_overlap=occupied_slice_overlap(pred, ex, axis=0))
                elif pred.any():
                    row.update(evaluate_masks(pred, ex, sp, [2.0], 0))
                else:
                    row.update(dice=0.0, occupied_slice_overlap=0.0)
                matched.append(row)

            # physical-operator 20-mm z control (replaces legacy-operator version)
            shifted, applied = shift_mask(ex, sp, 20.0, 0)
            matched.append(dict(common, annotator=ann, construct="ctrl_translate_z+20mm_physical",
                                included=True, reason="", applied_mm=applied,
                                dice=dice(iopr, shifted),
                                occupied_slice_overlap=occupied_slice_overlap(iopr, shifted, axis=0)))

            # graded translations: IOPR vs shifted expert, and expert vs its own shifted copy
            for (ax, sgn), mm in itertools.product(DIRECTIONS, SHIFTS_MM):
                shifted, applied = shift_mask(ex, sp, sgn * mm, ax)
                rec = dict(common, annotator=ann, axis=AXIS_NAME[ax], sign=sgn,
                           nominal_mm=mm, applied_mm=abs(applied),
                           subvoxel_noop=(applied == 0.0),
                           iopr_dice=dice(iopr, shifted) if iopr.any() else 0.0,
                           iopr_axial=occupied_slice_overlap(iopr, shifted, axis=0) if iopr.any() else 0.0,
                           self_dice=dice(ex, shifted),
                           self_axial=occupied_slice_overlap(ex, shifted, axis=0))
                if a.nsd and iopr.any() and shifted.any():
                    rec["iopr_nsd2"] = normalized_surface_dice(iopr, shifted, sp, 2.0)
                trans.append(rec)

        case_cache[plane] = (iopr, experts, sp, common)

        # expert vs expert, stratified
        for (a1, e1), (a2, e2) in itertools.combinations(sorted(experts.items()), 2):
            r = dict(common, pair=f"{a1}-{a2}")
            r.update(evaluate_masks(e1, e2, sp, [2.0], 0))
            pairs.append(r)
        print(f"{case_id} {plane} {strat} experts={sorted(experts)}", flush=True)

      # wrong-plane control, physical operator: IOPR of plane P vs expert of the other plane
      if {"HR", "SR"} <= set(case_cache):
        for p_, q_ in (("HR", "SR"), ("SR", "HR")):
            iopr_p, _, sp_p, common_p = case_cache[p_]
            _, experts_q, sp_q, _ = case_cache[q_]
            for ann, ex_q in experts_q.items():
                if ex_q.shape == iopr_p.shape and np.allclose(sp_p, sp_q, atol=1e-6):
                    matched.append(dict(common_p, annotator=ann, construct="ctrl_wrong_plane_physical",
                                        included=True, reason="",
                                        dice=dice(iopr_p, ex_q),
                                        occupied_slice_overlap=occupied_slice_overlap(iopr_p, ex_q, axis=0)))

    m = pd.DataFrame(matched)
    t = pd.DataFrame(trans)
    e = pd.DataFrame(pairs)
    m.to_csv(out / "matched_and_controls.csv", index=False)
    t.to_csv(out / "translation.csv", index=False)
    e.to_csv(out / "expert_pairs.csv", index=False)

    metric_cols = [c for c in ("dice", "nsd_2mm", "assd_mm", "hd95_mm", "occupied_slice_overlap")
                   if c in m.columns]

    def summarise(df, keys, cols):
        spec = {f"{c}_{k}": (c, k) for c in cols for k in ("mean", "std", "count")}
        return df.groupby(keys).agg(**spec).reset_index()

    mi = m[m.included == True]  # noqa: E712
    for strat_keys, tag in ((["plane", "construct", "annotator"], "by_annotator"),
                            (["plane", "construct"], "pooled")):
        for with_stratum in (False, True):
            keys = strat_keys + (["stratum"] if with_stratum else [])
            summarise(mi, keys, metric_cols).to_csv(
                out / f"summary_matched_{tag}{'_by_stratum' if with_stratum else ''}.csv", index=False)

    # translation: mean over annotators/cases/directions, excluding sub-voxel no-ops
    tv = t[~t.subvoxel_noop]
    tcols = [c for c in ("iopr_dice", "iopr_axial", "iopr_nsd2", "self_dice", "self_axial") if c in t]
    summarise(tv, ["plane", "nominal_mm"], tcols).to_csv(out / "summary_translation.csv", index=False)
    summarise(tv, ["plane", "stratum", "nominal_mm"], tcols).to_csv(
        out / "summary_translation_by_stratum.csv", index=False)
    summarise(tv, ["plane", "axis", "nominal_mm"], tcols).to_csv(
        out / "summary_translation_by_axis.csv", index=False)
    t.groupby(["stratum", "axis", "nominal_mm"]).subvoxel_noop.mean().reset_index().to_csv(
        out / "translation_subvoxel_noop_rate.csv", index=False)

    ecols = [c for c in metric_cols if c in e]
    summarise(e, ["plane", "pair"], ecols).to_csv(out / "summary_expert_pairs.csv", index=False)
    summarise(e, ["plane", "pair", "stratum"], ecols).to_csv(
        out / "summary_expert_pairs_by_stratum.csv", index=False)

    # case counts per stratum (for the cohort/flow figure)
    (m.drop_duplicates(["case_id"])[["case_id", "spacing_z_mm", "stratum"]]
       .sort_values("case_id").to_csv(out / "case_strata.csv", index=False))
    print(f"done -> {out.resolve()}")


if __name__ == "__main__":
    main()

# IOPR Publication Release v1.3

Publication-grade analysis code for the manuscript:

**Computational Formalisation of Surgical Spatial Knowledge Using Interorgan Geometry**

## Scientific scope

This repository evaluates a patient-specific **interorgan proximity region (IOPR)**.

It does **not** claim that the geometric output is biological fascia or a true surgical dissection plane.

Two operators are intentionally separated:

- `physical_iopr`: spacing-aware Euclidean distance in physical millimetres.
- `legacy_iopr`: repeated six-connected voxel dilation retained only for transparent audit/sensitivity analysis.

## What this release supports

Given organ masks and expert annotations listed in `manifest.csv`, the pipeline can generate:

- HR and SR algorithm-to-expert metrics;
- expert-expert pairwise metrics;
- DSC, NSD, ASSD, HD95 and occupied-slice overlap;
- 20-mm translation controls;
- wrong-plane controls;
- deterministic compatible-grid wrong-case controls;
- physical-mm radius sweep;
- legacy voxel-radius sweep;
- construct-constrained Dice ceiling;
- case-level source data;
- explicit inclusion/exclusion and geometry-QC records;
- run metadata with manifest hash and configuration;
- publication-ready summary tables and figures.

## Key implementation safeguards

- **HD95 definition**: max of the two directed 95th percentiles.
- **ASSD definition**: pooled, surface-point-weighted symmetric mean.
- **No silent resampling** in the primary analysis.
- **Optional geometry reconciliation tool** is provided and must be run explicitly.
- **Nearest-neighbour physical-space resampling** only for labels/masks.
- **Streaming/groupwise evaluation** avoids caching the full study in memory.
- **No manuscript result is hard-coded**.
- **Negative-control legacy radius is explicit in configuration**.
- **No target-conditioned synthetic/degradation routine is present**.

## Install

Python 3.11 recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

## Manifest

Copy `examples/manifest_template.csv` to `manifest.csv`.

Required columns:

- `case_id`
- `plane` (`HR` or `SR`)
- `annotator`
- `organ_a`
- `organ_b`
- `expert_mask`

Optional:

- `expert_segment_name`
- `reference_image`

Paths may be absolute or relative to the manifest location.

## Inspect Slicer segment names

For `.seg.nrrd` annotations, inspect exact segment metadata first:

```bash
python scripts/list_segments.py path/to/annotation.seg.nrrd
```

The pipeline uses pynrrd for Slicer `SegmentN_*` metadata and SimpleITK for image geometry. Segment names are matched exactly, including literal escape sequences such as `\\n` when present in the Slicer header.

## Step 1 — audit geometry

```bash
python scripts/audit_geometry.py --manifest manifest.csv --out geometry_audit.csv
```

## Step 2 — if needed, reconcile expert masks explicitly

```bash
python scripts/reconcile_geometry.py \
  --manifest manifest.csv \
  --out-manifest manifest_reconciled.csv \
  --out-dir reconciled_masks \
  --audit reconciled_geometry_audit.csv
```

This performs nearest-neighbour resampling into the organ-A reference grid using image origin, spacing and direction. It records pre/post geometry and voxel counts. No mask is silently altered.

## Step 3 — run the complete analysis

```bash
python scripts/run_all.py \
  --manifest manifest_reconciled.csv \
  --config config/analysis.json \
  --out results
```

`negative_control_radius_mm` sets the physical radius used for the
translation, wrong-plane and wrong-case controls. The default is the
prespecified primary radius, 3 mm, so controls use the same physical-space
operator as the matched analysis.

## Step 4 — generate figures

```bash
python scripts/make_figures.py --results results
```

## Tests

```bash
pytest -q
```

A static audit is also included:

```bash
python scripts/verify_no_hardcoded_results.py
```

## Data availability

The source CT examinations and organ labels used in this study are from the publicly available AMOS dataset.

The expert annotations used in the revision analyses are publicly available in this repository under [`expert_annotations/`](expert_annotations/). The three annotation sets are provided as A, B and C, corresponding to the three independent expert annotation sets used in the manuscript.

Case-level source data supporting the r = 3 mm feasibility analysis are provided in the accompanying reproducibility materials. Code required to reproduce the physical-space IOPR construction, evaluation metrics, sensitivity analyses and negative-control analyses is provided in this repository.

## License

MIT.


## Public release status

This software package is ready to publish as a GitHub release. After the GitHub release is public, archive the same release on Zenodo and add the assigned DOI to `CITATION.cff` and the manuscript Code Availability statement.


## Analyses reported in the manuscript

`revision2/` contains the manuscript analysis scripts and archived case-level results. The NumPy readers avoid
the SimpleITK dependency for this path; pandas and Matplotlib are still required for tables and figures.
Full image-based reproduction requires the corresponding AMOS images and organ labels, which are not bundled.
Segments are assigned to HR/SR by anatomical name, not file order; surrounding whitespace in Slicer
segment names is tolerated. The adjudication rules stated in the Methods are applied identically in every script:
annotator B amos_0297 is excluded for both regions (two segments share one name), annotator C amos_0043 HR is
excluded (undefined label `LR_plane`), and comparisons that cannot be evaluated (amos_0057 SR: no spleen in the
AMOS labels; empty SR segments of annotators A and C in amos_0064) are excluded from all means.

```bash
# AMOS22 images/labels for the 40 cases in AMOS_DIR/{imagesTr,labelsTr}
# These commands also work in PowerShell. The runner creates OUT if needed.
python -I revision2/scripts/run_cases.py --repo . --amos AMOS_DIR --out OUT
python -I revision2/scripts/merge_results.py OUT OUT/res
python -I revision2/scripts/supplementary_analyses.py --repo . --amos AMOS_DIR --out OUT/res
python -I revision2/scripts/expert_composition.py --repo . --amos AMOS_DIR --out OUT/res/T_expert_composition.csv
python -I revision2/scripts/final_controls.py --repo . --amos AMOS_DIR --out OUT/res
python -I revision2/scripts/case_level_stats.py OUT/res OUT/res OUT/res
python -I revision2/scripts/final_controls_stats.py OUT/res OUT/res
python -I revision2/scripts/make_figure1.py --repo . --amos AMOS_DIR --vm OUT/res/case_level_volume_matched.csv --out OUT/Fig1_method
python -I revision2/scripts/make_figures_2_3_5.py OUT/res OUT/res OUT/res OUT
python -I revision2/scripts/make_figure4.py --repo . --amos AMOS_DIR --out OUT/Fig4_CT_overlay
```

The case runner returns a nonzero exit code if any case fails. It resumes only cases with a successful completion
marker and all three case-level output files. Use `--force` after changing input data or analysis settings.

To regenerate case-level summary statistics and Figures 2, 3 and 5 from the archived CSVs without CT data:

```bash
python -I revision2/scripts/case_level_stats.py revision2/results revision2/results results/recomputed
python -I revision2/scripts/final_controls_stats.py revision2/results results/recomputed
python -I revision2/scripts/make_figures_2_3_5.py revision2/results revision2/results results/recomputed results/figures
```

This checks aggregation and rendering from the supplied case-level results, not the original image-based
measurements. Empty organ masks are rejected as unevaluable, and ambiguous duplicate segment names are rejected
before selection. The existing exclusion records and archived study measurements are retained.

The 2026-11-28 recomputed summaries are provided in [`revision2/recomputed_summary/`](revision2/recomputed_summary/).
They agree with the archived equal-volume and exact-displacement tables. Two archived tables do not reproduce
exactly: `S_case_level_specificity.csv` has different bootstrap interval endpoints in 13 rows (maximum absolute
difference 0.002083), and `S_slice_thickness_case_level.csv` has different interval strings in six thin-slice
and three thick-slice entries. Their point estimates, sample sizes and test statistics agree. The cause of the
interval differences has not been established. The archived tables remain in `revision2/results/`; the current
scripts generate the recomputed versions. See `TEST_REPORT.txt` for the verification scope.

Case-level outputs for every reported number are in `revision2/results/` (`case_level_*.csv`, summary tables
`T_*.csv` and `S_*.csv`, cohort table `Supplementary_Table1_cohort.csv`). The annotation protocol is in
`docs/annotation_protocol.md` (Supplementary Note 1).

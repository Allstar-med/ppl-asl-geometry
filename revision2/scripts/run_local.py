"""Run run_revision2.py with numpy-only IO (no SimpleITK) on AMOS + repo expert annotations.
python -I run_local.py --repo REPO --amos AMOS22_DIR --out OUT [--cases ...]"""
import argparse, sys, types
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import npio

ORGANS = {"HR": (6, 2), "SR": (1, 3)}   # AMOS: 6 liver, 2 R kidney, 1 spleen, 3 L kidney

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True); p.add_argument("--amos", required=True)
    p.add_argument("--out", required=True); p.add_argument("--cases", nargs="*")
    p.add_argument("--nsd", action="store_true")
    a = p.parse_args()
    repo, amos = Path(a.repo).resolve(), Path(a.amos).resolve()
    sys.modules["SimpleITK"] = types.ModuleType("SimpleITK")
    sys.path.insert(0, str(repo / "src"))
    import iopr.analysis as A
    em = pd.read_csv(repo / "expert_annotations" / "manifest.csv")
    em = em[em.status == "available"]
    avail = {p_.stem.replace(".nii", "") for p_ in (amos / "labelsTr").glob("amos_*.nii.gz")}
    cases = sorted(set(em.case_id) & avail if not a.cases else set(a.cases))
    rows = []
    for _, r in em[em.case_id.isin(cases)].iterrows():
        hr, sr = npio.split_planes(r.segment_names)
        rows += [dict(case_id=r.case_id, plane="HR", annotator=r.annotation_set, file=r.file, seg=hr),
                 dict(case_id=r.case_id, plane="SR", annotator=r.annotation_set, file=r.file, seg=sr)]
    man = pd.DataFrame(rows)
    man_path = Path(a.out) / "_manifest_local.csv"; man_path.parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(man_path, index=False)
    cache = {}
    def prepare(case_id):
        """Load labels + all experts of a case, crop to organs/experts bbox + 25 mm (exact for r<=25 mm)."""
        lab, aff = npio.read_nifti(amos / "labelsTr" / f"{case_id}.nii.gz")
        sp = npio.spacing_zyx_from_aff(aff)
        exps = {}
        for _, r in man[man.case_id == case_id].iterrows():
            try:
                exps[(r.plane, r.annotator)] = npio.load_segment_on_ref(repo / r.file, r.seg, lab.shape, aff)
            except Exception as exc:
                exps[(r.plane, r.annotator)] = exc
        keep = np.isin(lab, [1, 2, 3, 6])
        for v in exps.values():
            if isinstance(v, np.ndarray):
                keep |= v
        idx = np.argwhere(keep)
        m = np.ceil(25.0 / np.array(sp)).astype(int)
        lo = np.maximum(idx.min(0) - m, 0); hi = np.minimum(idx.max(0) + m + 1, lab.shape)
        sl = tuple(slice(l, h) for l, h in zip(lo, hi))
        lab = np.ascontiguousarray(lab[sl])
        exps = {k: (np.ascontiguousarray(v[sl]) if isinstance(v, np.ndarray) else v) for k, v in exps.items()}
        return lab, exps, sp
    def load_row_masks(row, base):
        if row.case_id not in cache:
            cache.clear()
            cache[row.case_id] = prepare(row.case_id)
        lab, exps, sp = cache[row.case_id]
        ex = exps[(row.plane, row.annotator)]
        if isinstance(ex, Exception):
            raise ex
        la, lb = ORGANS[row.plane]
        return lab == la, lab == lb, ex, sp
    A.load_row_masks = load_row_masks
    argv = ["run_revision2.py", "--repo", str(repo), "--manifest", str(man_path), "--out", a.out]
    if a.nsd: argv.append("--nsd")
    sys.argv = argv
    src = (HERE / "run_revision2.py").read_text().replace('if __name__ == "__main__":\n    main()', "")
    g = {"__name__": "rr2"}; exec(compile(src, "run_revision2.py", "exec"), g); g["main"]()

if __name__ == "__main__":
    main()

"""Sequential case runner for Windows, macOS and Linux; failures return a nonzero exit code."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUIRED_OUTPUTS = ("matched_and_controls.csv", "translation.csv", "expert_pairs.csv")


def run_case(repo, amos, out, case, nsd=False, force=False):
    case_out = out / case
    marker = case_out / "completed.json"
    settings = {"case": case, "nsd": nsd}
    complete = all((case_out / name).is_file() for name in REQUIRED_OUTPUTS)
    if not force and marker.is_file() and complete:
        if json.loads(marker.read_text(encoding="utf-8")) == settings:
            return True
    out.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    command = [sys.executable, "-I", str(HERE / "run_local.py"), "--repo", str(repo),
               "--amos", str(amos), "--out", str(case_out), "--cases", case]
    if nsd:
        command.append("--nsd")
    with (out / f"{case}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode or not all((case_out / name).is_file() for name in REQUIRED_OUTPUTS):
        return False
    marker.write_text(json.dumps(settings) + "\n", encoding="utf-8")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--amos", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--nsd", action="store_true")
    parser.add_argument("--force", action="store_true", help="Recompute after changing inputs or analysis settings")
    args = parser.parse_args()
    with (args.repo / "expert_annotations/manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        known = {r["case_id"] for r in csv.DictReader(f) if r["status"] == "available"}
    cases = sorted(set(args.cases) if args.cases else known)
    missing = [c for c in cases if c not in known or not (args.amos / "labelsTr" / f"{c}.nii.gz").is_file()]
    if missing:
        parser.error("Unknown cases or missing AMOS labels: " + ", ".join(missing))
    failed = []
    for case in cases:
        ok = run_case(args.repo.resolve(), args.amos.resolve(), args.out.resolve(), case, args.nsd, args.force)
        print(case, "ok" if ok else "FAILED", flush=True)
        if not ok:
            failed.append(case)
    if failed:
        print("Failed cases: " + ", ".join(failed), file=sys.stderr)
        return 1
    print(f"Completed {len(cases)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

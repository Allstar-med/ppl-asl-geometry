"""Regression tests for empty organs, ambiguous labels and interrupted case runs."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "revision2/scripts"))
from iopr.core import physical_iopr
from run_revision2 import constructs
import run_cases
import npio


@pytest.mark.parametrize("empty_first", [True, False])
def test_empty_organ_cannot_generate_iopr(empty_first):
    empty = np.zeros((5, 5, 5), dtype=bool)
    organ = empty.copy(); organ[0, 0, 0] = True
    a, b = (empty, organ) if empty_first else (organ, empty)
    assert not physical_iopr(a, b, (1, 1, 1), 3).any()
    assert not constructs(a, b, (1, 1, 1), 3)["IOPR"].any()


def test_duplicate_nrrd_segment_names_are_rejected(tmp_path):
    nrrd = pytest.importorskip("nrrd")
    path = tmp_path / "duplicate.seg.nrrd"
    nrrd.write(str(path), np.zeros((2, 2, 2), dtype=np.uint8), header={
        "space": "left-posterior-superior", "space directions": np.eye(3), "space origin": [0, 0, 0],
        "Segment0_Name": "HR", "Segment0_LabelValue": "1", "Segment1_Name": "HR", "Segment1_LabelValue": "2"})
    with pytest.raises(ValueError, match="duplicate segment"):
        npio.read_nrrd(path)


def test_partial_case_is_rerun_and_failure_has_no_completion_marker(tmp_path, monkeypatch):
    out = tmp_path / "output"; case = "amos_0001"
    (out / case).mkdir(parents=True)
    (out / case / "matched_and_controls.csv").write_text("partial")
    calls = []
    def failed(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(run_cases.subprocess, "run", failed)
    assert not run_cases.run_case(tmp_path, tmp_path, out, case)
    assert len(calls) == 1
    assert not (out / case / "completed.json").exists()


def test_successful_case_can_resume(tmp_path, monkeypatch):
    out = tmp_path / "new_output"; case = "amos_0001"
    calls = []
    def success(command, **kwargs):
        calls.append(command)
        folder = Path(command[command.index("--out") + 1]); folder.mkdir(parents=True)
        for name in run_cases.REQUIRED_OUTPUTS:
            (folder / name).write_text("case_id\namos_0001\n")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(run_cases.subprocess, "run", success)
    assert run_cases.run_case(tmp_path, tmp_path, out, case)
    assert run_cases.run_case(tmp_path, tmp_path, out, case)
    assert len(calls) == 1


def test_case_runner_returns_failure_status(tmp_path, monkeypatch):
    repo = tmp_path / "repo"; (repo / "expert_annotations").mkdir(parents=True)
    (repo / "expert_annotations/manifest.csv").write_text("case_id,status\namos_0001,available\n")
    amos = tmp_path / "amos"; (amos / "labelsTr").mkdir(parents=True)
    (amos / "labelsTr/amos_0001.nii.gz").touch()
    monkeypatch.setattr(run_cases, "run_case", lambda *args: False)
    monkeypatch.setattr(sys, "argv", ["run_cases.py", "--repo", str(repo), "--amos", str(amos), "--out", str(tmp_path / "out")])
    assert run_cases.main() == 1

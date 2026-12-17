"""``python -m jepadag``: ``selftest`` and ``audit-dyndag`` (in-process and as a subprocess)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import jepadag.__main__ as cli
from jepadag import __version__

from ._dyndag_fixtures import FOUR_RUNS, DyndagStoreWriter

REPO = Path(__file__).resolve().parents[2]


def run_module(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "jepadag", *args], cwd=REPO, capture_output=True,
                          text=True, timeout=120)


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "dyndag.db"
    w = DyndagStoreWriter(str(path))
    for run_id, (pid, answers, _) in FOUR_RUNS.items():
        w.sc_run(run_id, pid, answers)
    w.single_run("run-single", 4, "9")
    w.close()
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps({**{str(pid): g for pid, _, g in FOUR_RUNS.values()}, "4": "9"}))
    return str(path), str(gold)


# ----------------------------------------------------------------------------- selftest


def test_selftest_in_process(capsys):
    assert cli.main(["selftest"]) == 0
    out = capsys.readouterr().out
    assert out.count("PASS") == len(cli.selftest_checks()) == 5
    assert "selftest passed: 5 checks" in out and "FAIL" not in out


def test_selftest_reports_failures(monkeypatch, capsys):
    def broken() -> str:
        raise cli.SelftestFailure("planted value drifted")

    monkeypatch.setattr(cli, "selftest_checks", lambda: [("good", lambda: "ok"), ("broken", broken)])
    assert cli.run_selftest() == 1
    out = capsys.readouterr().out
    assert "PASS  good (ok)" in out and "FAIL  broken: SelftestFailure: planted value drifted" in out
    assert "selftest FAILED: 1 of 2 checks" in out


def test_selftest_as_module_subprocess():
    proc = run_module("selftest", "-q")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip() == f"selftest passed: 5 checks (jepadag {__version__})"


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0 and capsys.readouterr().out.strip() == f"jepadag {__version__}"


# ----------------------------------------------------------------------------- audit-dyndag


def test_audit_dyndag_json(store, capsys):
    path, gold = store
    assert cli.main(["audit-dyndag", path, "--gold", gold, "--judge", "numeric", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    s = data["summary"]
    assert (s["runs_total"], s["runs_audited"], s["runs_skipped"]) == (5, 4, 1)
    assert (s["tie_break"], s["strict_plurality"], s["normalization_artifact"], s["none"]) == (1, 1, 1, 1)
    assert s["dilutions"] == 3 and s["tie_share"] == "1/3" and s["skipped"] == {"no_completed_phi": 1}
    kinds = {r["run_id"]: (r["dilution"] or {}).get("kind") for r in data["runs"]}
    assert kinds == {"run-tie": "tie_break", "run-strict": "strict_plurality", "run-clean": "none",
                     "run-normart": "normalization_artifact", "run-single": None}
    assert data["judge"] == "numeric_judge" and data["norm"] is None


def test_audit_dyndag_table_and_norm(store, capsys):
    path, gold = store
    assert cli.main(["audit-dyndag", path, "--gold", gold, "--norm", "strip"]) == 0
    out = capsys.readouterr().out
    header = out.splitlines()[0].split()
    assert header == ["run_id", "problem", "K", "answers", "gold", "merged", "kind", "p_relabel", "consistent"]
    assert "skipped:no_completed_phi" in out and "tie_share 1/3" in out
    assert "dilutions 3: tie_break 1, strict_plurality 2, normalization_artifact 0" in out  # no judge


def test_audit_dyndag_errors(tmp_path, store, capsys):
    path, gold = store
    assert cli.main(["audit-dyndag", str(tmp_path / "missing.db"), "--gold", gold]) == 1
    assert "no such store file" in capsys.readouterr().err
    assert cli.main(["audit-dyndag", path, "--gold", str(tmp_path / "missing.json")]) == 1
    with pytest.raises(SystemExit):
        cli.main(["audit-dyndag", path, "--gold", gold, "--norm", "bogus"])
    with pytest.raises(SystemExit):
        cli.main(["audit-dyndag", path])  # --gold is required


def test_audit_dyndag_as_module_subprocess(store):
    path, gold = store
    proc = run_module("audit-dyndag", path, "--gold", gold, "--judge", "numeric", "--json")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["summary"]["tie_break"] == 1

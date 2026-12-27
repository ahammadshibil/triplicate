import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from triplicate.executor import run_replicates
from triplicate.local_executor import LocalExecutor, RESULT_MARKER
from triplicate.manifest import Manifest, sha256_text
from triplicate.result import ReplicateSet, RunResult
from triplicate.review import FixtureWorker, label_exchange

CLAIM = "The picking error rate fell by 40%."
BASE = Manifest("test", "1", "", "", 7, sha256_text(CLAIM))


@pytest.mark.parametrize("mode", ["fixed", "varying"])
def test_offline_review_command(tmp_path, mode):
    path = tmp_path / "attempts.json"
    command = [sys.executable, "-m", "triplicate.review", "--out", str(path)]
    if mode == "varying":
        command.extend(["--seed-mode", mode])
    subprocess.run(command, cwd=Path(__file__).parents[1] / "src", check=True)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "ac.attempts.v1"
    assert data["visibility"] == "private"
    assert "review_state" not in data
    assert (data["claim_id"], data["claim_text"]) == ("tray-errors", CLAIM)
    assert data["config"]["seed_mode"] == mode
    assert data["config"]["base_manifest"]["input_sha256"] == BASE.input_sha256
    assert data["totals"] == {"requested": 3, "succeeded": 2, "failed": 1}
    rows = data["attempts"]
    assert [r["seed"] for r in rows] == ([7, 7, 7] if mode == "fixed" else [7, 8, 9])
    assert len({r["run_id"] for r in rows}) == (1 if mode == "fixed" else 3)
    assert len({r["attempt_id"] for r in rows}) == 3
    assert [r["label"] for r in rows] == ["supports", None, "contradicts"]
    assert [r["status"] for r in rows] == ["ok", "timeout", "ok"]
    assert data["label_changes"] == [{
        "from_attempt_id": rows[0]["attempt_id"], "to_attempt_id": rows[2]["attempt_id"],
        "from_label": "supports", "to_label": "contradicts",
    }]


def test_real_subprocess_failures_stay_in_denominator(tmp_path, monkeypatch):
    (tmp_path / "label_stub.py").write_text(
        f"""
import json, sys, time
seed = json.loads(sys.argv[1])["seed"]
if seed == 8:
    time.sleep(30)
if seed == 9:
    sys.exit("private failure details")
print({RESULT_MARKER!r})
print(json.dumps({{"label": "insufficient"}}))
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    report = run_replicates(LocalExecutor(module="label_stub"), BASE, 4, timeout_s=2)
    data = label_exchange(report, "tray-errors", CLAIM)
    assert data["config"]["seed_mode"] == "varying"
    assert data["totals"] == {"requested": 4, "succeeded": 2, "failed": 2}
    assert [row["status"] for row in data["attempts"]] == ["ok", "timeout", "error", "ok"]
    assert data["label_changes"] == []
    assert "private failure details" not in json.dumps(data)


def test_identical_manifests_preserve_attempt_identity(tmp_path):
    report = run_replicates(FixtureWorker(), BASE, 3, seed_mode="fixed")
    first, second, _ = report.replicates.results
    assert first.run_id == second.run_id == BASE.run_id
    assert first.attempt_id and first.attempt_id != second.attempt_id
    path = tmp_path / "attempt.json"
    second.write(path)
    assert RunResult.read(path) == second
    with pytest.raises(ValueError, match="same run twice"):
        ReplicateSet([first, replace(second, attempt_id=first.attempt_id)])


def test_refuse_misbound_claim_or_configuration():
    report = run_replicates(FixtureWorker(), BASE, 3)
    with pytest.raises(ValueError, match="claim"):
        label_exchange(report, "tray-errors", "A different claim.")
    with pytest.raises(ValueError, match="configuration"):
        label_exchange(replace(report, seed_mode="fixed"), "tray-errors", CLAIM)
    with pytest.raises(ValueError, match="seed_mode"):
        run_replicates(FixtureWorker(), BASE, 3, seed_mode="typo")

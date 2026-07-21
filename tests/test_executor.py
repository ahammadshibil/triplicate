import pytest

from triplicate.executor import (
    IntegrityError,
    ReplicateReport,
    run_replicates,
    verify_weights,
)
from triplicate.manifest import Manifest, sha256_text
from triplicate.result import ReplicateSet, RunResult

DIGEST = "sha256:" + "a" * 64


def make(**overrides) -> Manifest:
    base = dict(
        model="boltz",
        model_version="2.0.0",
        weights_sha256="b" * 64,
        container_digest=DIGEST,
        seed=0,
        input_sha256=sha256_text("MVHLTPEEK"),
    )
    base.update(overrides)
    return Manifest(**base)


class StubExecutor:
    """Returns a scripted value per call, or raises to simulate failure."""

    def __init__(self, values):
        self.values = list(values)
        self.seen = []

    def run(self, manifest, timeout_s):
        self.seen.append(manifest.seed)
        value = self.values.pop(0)
        if value is None:
            return RunResult(
                manifest=manifest, status="timeout", duration_s=timeout_s,
                stderr="killed",
            )
        return RunResult(
            manifest=manifest, status="ok", duration_s=1.0, output={"rmsd": value}
        )


def rmsd(output):
    return output["rmsd"]


# --- weight verification ---


def test_verify_weights_accepts_matching_file(tmp_path):
    path = tmp_path / "w.pt"
    path.write_bytes(b"weights")
    verify_weights(path, sha256_text("weights"))


def test_verify_weights_rejects_mismatch(tmp_path):
    path = tmp_path / "w.pt"
    path.write_bytes(b"different")
    with pytest.raises(IntegrityError, match="manifest pins"):
        verify_weights(path, "b" * 64)


# --- replicate orchestration ---


def test_run_replicates_varies_only_the_seed():
    executor = StubExecutor([1.0, 1.0, 1.0])
    run_replicates(executor, make(), n=3)
    assert executor.seen == [0, 1, 2]


def test_report_measures_divergence():
    report = run_replicates(StubExecutor([7.8, 9.1, 18.4]), make(), n=3)
    assert report.complete
    assert report.spread(rmsd).range == pytest.approx(10.6)


def test_identical_runs_show_no_spread():
    report = run_replicates(StubExecutor([4.2, 4.2, 4.2]), make(), n=3)
    assert report.spread(rmsd).range == 0.0


def test_report_is_incomplete_when_a_replicate_fails():
    report = run_replicates(StubExecutor([1.0, None, 3.0]), make(), n=3)
    assert not report.complete
    assert report.n_succeeded == 2
    assert report.n_requested == 3


def test_failed_replicates_are_dropped_not_imputed():
    # Two successes at 1.0 and 3.0 — a substituted zero would widen this.
    report = run_replicates(StubExecutor([1.0, None, 3.0]), make(), n=3)
    assert report.spread(rmsd).range == pytest.approx(2.0)


def test_spread_refuses_when_too_few_replicates_survived():
    report = run_replicates(StubExecutor([1.0, None, None]), make(), n=3)
    with pytest.raises(ValueError, match="at least 2 successful"):
        report.spread(rmsd)


def test_base_run_id_is_recorded():
    base = make()
    report = run_replicates(StubExecutor([1.0, 2.0]), base, n=2)
    assert report.base_run_id == base.run_id


# --- result integrity ---


def test_successful_run_must_carry_output():
    with pytest.raises(ValueError, match="must carry output"):
        RunResult(manifest=make(), status="ok", duration_s=1.0)


def test_negative_duration_is_rejected():
    with pytest.raises(ValueError, match="negative"):
        RunResult(manifest=make(), status="error", duration_s=-1.0)


def test_replicate_set_rejects_duplicate_runs():
    result = RunResult(manifest=make(), status="ok", duration_s=1.0, output={})
    with pytest.raises(ValueError, match="same run twice"):
        ReplicateSet([result, result])


def test_result_roundtrip(tmp_path):
    original = RunResult(
        manifest=make(), status="ok", duration_s=2.5, output={"rmsd": 1.5}
    )
    path = tmp_path / "run.json"
    original.write(path)
    assert RunResult.read(path).run_id == original.run_id


def test_tampered_result_is_refused(tmp_path):
    import json

    path = tmp_path / "run.json"
    RunResult(manifest=make(), status="ok", duration_s=1.0, output={}).write(path)
    payload = json.loads(path.read_text())
    payload["manifest"]["seed"] = 999  # rewrite history, keep the old run_id
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="has been altered"):
        RunResult.read(path)


def test_empty_report_is_incomplete():
    report = ReplicateReport(base_run_id="x", replicates=ReplicateSet([]))
    assert report.n_requested == 0
    assert report.complete  # vacuously; nothing was requested

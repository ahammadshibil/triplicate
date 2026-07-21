"""Covers ModalExecutor's result classification.

`predict` is duck-typed — anything with `.remote()` works — so the failure
handling can be exercised without Modal installed or credentials present. The
`build_app` path genuinely requires Modal and is not covered here.
"""

import pytest

from triplicate.manifest import Manifest, sha256_text
from triplicate.modal_executor import ModalExecutor

DIGEST = "sha256:" + "a" * 64


def make() -> Manifest:
    return Manifest(
        model="boltz",
        model_version="2.0.0",
        weights_sha256="b" * 64,
        container_digest=DIGEST,
        seed=0,
        input_sha256=sha256_text("MVHLTPEEK"),
    )


class StubPredict:
    def __init__(self, returns=None, raises=None):
        self.returns = returns
        self.raises = raises
        self.calls = []

    def remote(self, manifest_json):
        self.calls.append(manifest_json)
        if self.raises is not None:
            raise self.raises
        return self.returns


class FunctionTimeoutError(Exception):
    """Mirrors Modal's timeout exception by name."""


def test_successful_call_returns_output():
    executor = ModalExecutor(predict=StubPredict(returns={"rmsd": 1.2}))
    result = executor.run(make(), timeout_s=60)
    assert result.ok
    assert result.output == {"rmsd": 1.2}


def test_manifest_is_passed_as_canonical_json():
    predict = StubPredict(returns={})
    manifest = make()
    ModalExecutor(predict=predict).run(manifest, timeout_s=60)
    assert predict.calls == [manifest.canonical_json()]


def test_timeout_is_classified_as_timeout():
    executor = ModalExecutor(predict=StubPredict(raises=FunctionTimeoutError("killed")))
    result = executor.run(make(), timeout_s=60)
    assert result.status == "timeout"
    assert "FunctionTimeoutError" in result.stderr


def test_other_failures_are_classified_as_error():
    executor = ModalExecutor(predict=StubPredict(raises=RuntimeError("cuda oom")))
    result = executor.run(make(), timeout_s=60)
    assert result.status == "error"
    assert "cuda oom" in result.stderr


def test_non_dict_output_is_an_error_not_a_success():
    executor = ModalExecutor(predict=StubPredict(returns=[1, 2, 3]))
    result = executor.run(make(), timeout_s=60)
    assert result.status == "error"
    assert "got list" in result.stderr


def test_failed_run_still_carries_its_manifest():
    executor = ModalExecutor(predict=StubPredict(raises=RuntimeError("boom")))
    manifest = make()
    assert executor.run(manifest, timeout_s=60).run_id == manifest.run_id


def test_duration_is_recorded_on_failure():
    executor = ModalExecutor(predict=StubPredict(raises=RuntimeError("boom")))
    assert executor.run(make(), timeout_s=60).duration_s >= 0


def test_build_app_rejects_mutable_tags():
    pytest.importorskip("modal")
    from triplicate.modal_executor import build_app

    with pytest.raises(ValueError, match="immutable digest"):
        build_app("t", "myimage:latest", workload=lambda _: {})

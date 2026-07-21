"""LocalExecutor is tested against a real subprocess, not a stub.

The whole point of it is process behaviour — exit codes, timeouts, output
recovery from a noisy stream — so mocking the subprocess would test nothing
that matters. These run a throwaway module instead.
"""

import sys

import pytest

from triplicate.local_executor import RESULT_MARKER, LocalExecutor, environment_digest
from triplicate.manifest import Manifest, sha256_text

DIGEST = "sha256:" + "a" * 64


def make(**overrides) -> Manifest:
    base = dict(
        model="stub",
        model_version="0",
        weights_sha256="b" * 64,
        container_digest=DIGEST,
        seed=0,
        input_sha256=sha256_text("x"),
    )
    base.update(overrides)
    return Manifest(**base)


@pytest.fixture
def stub_module(tmp_path, monkeypatch):
    """Writes a module whose behaviour is chosen by the manifest's seed."""
    pkg = tmp_path / "stubmod.py"
    pkg.write_text(
        f"""
import json, sys, time
MARKER = {RESULT_MARKER!r}
manifest = json.loads(sys.argv[1])
seed = manifest["seed"]
if seed == 1:
    sys.stderr.write("deliberate failure\\n")
    raise SystemExit(1)
if seed == 2:
    time.sleep(30)
if seed == 3:
    print("noise, no marker")
    raise SystemExit(0)
if seed == 4:
    print(MARKER)
    print("not valid json {{")
    raise SystemExit(0)
print("tqdm-style progress noise")
print(MARKER)
print(json.dumps({{"value": seed * 1.5}}))
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    return LocalExecutor(module="stubmod", python=sys.executable)


def run(executor, tmp_path, **kw):
    import os

    os.environ["PYTHONPATH"] = str(tmp_path)
    return executor.run(make(**kw), timeout_s=kw.pop("timeout_s", 60))


def test_successful_run_returns_payload(stub_module, tmp_path):
    result = run(stub_module, tmp_path, seed=6)
    assert result.ok
    assert result.output == {"value": 9.0}


def test_payload_is_recovered_from_noisy_stdout(stub_module, tmp_path):
    """Boltz, Lightning and tqdm all write to stdout; the marker finds the JSON."""
    assert run(stub_module, tmp_path, seed=6).output == {"value": 9.0}


def test_nonzero_exit_is_an_error(stub_module, tmp_path):
    result = run(stub_module, tmp_path, seed=1)
    assert result.status == "error"
    assert "deliberate failure" in result.stderr


def test_timeout_kills_the_process(stub_module, tmp_path):
    result = stub_module.run(make(seed=2), timeout_s=2)
    assert result.status == "timeout"
    assert "killed after" in result.stderr


def test_missing_marker_is_an_error(stub_module, tmp_path):
    result = run(stub_module, tmp_path, seed=3)
    assert result.status == "error"
    assert "no result marker" in result.stderr


def test_unparseable_payload_is_an_error(stub_module, tmp_path):
    result = run(stub_module, tmp_path, seed=4)
    assert result.status == "error"
    assert "no result marker" in result.stderr


def test_failed_run_keeps_its_manifest(stub_module, tmp_path):
    manifest = make(seed=1)
    assert stub_module.run(manifest, timeout_s=60).run_id == manifest.run_id


# --- environment digest ---


def test_digest_is_stable_for_the_same_versions():
    a = environment_digest(boltz="2.0.0", torch="2.5.1")
    b = environment_digest(torch="2.5.1", boltz="2.0.0")
    assert a == b


def test_digest_changes_with_a_version():
    a = environment_digest(boltz="2.0.0")
    b = environment_digest(boltz="2.0.1")
    assert a != b


def test_digest_is_accepted_by_a_manifest():
    """Must satisfy the same immutability check a real image digest does."""
    digest = environment_digest(boltz="2.0.0")
    assert make(container_digest=digest).container_digest == digest


def test_empty_digest_is_refused():
    with pytest.raises(ValueError, match="at least one version"):
        environment_digest()

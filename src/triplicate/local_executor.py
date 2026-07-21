"""Local executor: one subprocess per run.

For a single user on one machine — a workstation, a Colab or Kaggle session.
It does not provide the isolation the Modal executor does, and is not suitable
for running other people's inputs: a subprocess inherits this process's
environment, so anything in it is visible to the workload.

What it does preserve is the part that affects the measurement. Each run gets a
fresh interpreter, so no state carries between replicates through a shared
namespace, and the timeout kills the process rather than asking a thread to
stop — a thread blocked in a C extension would ignore the request and keep
holding the GPU.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass, field

from triplicate.manifest import Manifest, sha256_text
from triplicate.result import RunResult

# Marker the workload prints before its JSON payload, so the result can be
# recovered from a stream that also carries progress bars and library chatter.
RESULT_MARKER = "===TRIPLICATE-RESULT==="


@dataclass
class LocalExecutor:
    """Runs the workload as `python -m <module> <manifest-json>`."""

    module: str = "triplicate.workloads.boltz"
    python: str = field(default_factory=lambda: sys.executable)

    def run(self, manifest: Manifest, timeout_s: float = 1800.0) -> RunResult:
        started = time.monotonic()
        try:
            completed = subprocess.run(
                [self.python, "-m", self.module, manifest.canonical_json()],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return RunResult(
                manifest=manifest,
                status="timeout",
                duration_s=time.monotonic() - started,
                stderr=f"killed after {timeout_s}s",
            )

        elapsed = time.monotonic() - started
        if completed.returncode != 0:
            return RunResult(
                manifest=manifest,
                status="error",
                duration_s=elapsed,
                stderr=(completed.stderr or completed.stdout)[-4000:],
            )

        payload = _extract_result(completed.stdout)
        if payload is None:
            return RunResult(
                manifest=manifest,
                status="error",
                duration_s=elapsed,
                stderr=f"no result marker in output; last lines:\n{completed.stdout[-2000:]}",
            )
        return RunResult(
            manifest=manifest, status="ok", duration_s=elapsed, output=payload
        )


def _extract_result(stdout: str) -> dict | None:
    if RESULT_MARKER not in stdout:
        return None
    _, _, tail = stdout.rpartition(RESULT_MARKER)
    try:
        return json.loads(tail.strip())
    except json.JSONDecodeError:
        return None


def environment_digest(**versions: str) -> str:
    """Stand-in for a container digest when there is no container.

    A manifest requires an immutable digest because a mutable tag would let the
    image drift. Outside a container there is no digest to record, so this
    hashes the versions that determine the result instead. It is weaker than a
    real image digest — it does not capture the CUDA driver or the base OS — and
    a run pinned this way is reproducible on the same machine, not portable
    across machines.
    """
    if not versions:
        raise ValueError("environment_digest needs at least one version to record")
    canonical = json.dumps(versions, sort_keys=True, separators=(",", ":"))
    return "sha256:" + sha256_text(canonical)

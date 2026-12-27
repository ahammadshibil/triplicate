"""Execution substrate.

An executor turns a manifest into a result. The contract it must honour:

- every run is isolated — no state carried between runs, no ambient credentials
- the timeout is enforced outside the workload, not by asking it to stop
- weights are verified against the manifest before anything runs

The second point is why this does not reuse the common pattern of running
model-generated code in the host process under a threading timeout. A thread
blocked in a C extension cannot be interrupted, so the timeout returns while the
work carries on consuming the machine.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Protocol
from uuid import uuid4

from triplicate.manifest import Manifest, SeedMode, replicate_manifests, sha256_file
from triplicate.result import ReplicateSet, RunResult
from triplicate.variance import Spread, spread


class IntegrityError(Exception):
    """Raised when what is on disk is not what the manifest pinned."""


def verify_weights(path: str | Path, expected_sha256: str) -> None:
    """Confirm the weights are the ones the manifest names.

    Cheap relative to inference, and without it the manifest is a claim rather
    than a guarantee.
    """
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise IntegrityError(
            f"weights at {path} hash to {actual[:16]}... but the manifest pins "
            f"{expected_sha256[:16]}..."
        )


class Executor(Protocol):
    """Runs one manifest to completion or to a timeout."""

    def run(self, manifest: Manifest, timeout_s: float) -> RunResult: ...


@dataclass(frozen=True)
class ReplicateReport:
    """The outcome of running one input N times."""

    base_run_id: str
    replicates: ReplicateSet
    seed_mode: SeedMode = "varying"
    timeout_s: float = 600.0

    @property
    def n_requested(self) -> int:
        return len(self.replicates.results)

    @property
    def n_succeeded(self) -> int:
        return len(self.replicates.succeeded)

    @property
    def complete(self) -> bool:
        """False when any replicate failed.

        Reported separately from the statistics: a spread computed over three of
        five runs is not the same measurement as one over five, and silently
        treating them alike is how partial failures disappear.
        """
        return self.n_succeeded == self.n_requested

    def spread(self, extract: Callable[[dict[str, Any] | None], float]) -> Spread:
        values = self.replicates.metrics(extract)
        if len(values) < 2:
            raise ValueError(
                f"need at least 2 successful replicates to measure spread, "
                f"got {len(values)} of {self.n_requested}"
            )
        return spread(values)


def run_replicates(
    executor: Executor,
    base: Manifest,
    n: int,
    timeout_s: float = 600.0,
    *,
    seed_mode: SeedMode = "varying",
) -> ReplicateReport:
    """Run n independent attempts, optionally keeping even the seed fixed.

    Runs sequentially and deliberately. Concurrency would be faster but would
    let replicates contend for the same GPU, and contention is itself a source
    of the variance being measured.
    """
    manifests = replicate_manifests(base, n, seed_mode=seed_mode)
    results = []
    for manifest in manifests:
        result = executor.run(manifest, timeout_s)
        if result.run_id != manifest.run_id:
            raise IntegrityError("executor returned a result for a different manifest")
        results.append(replace(result, attempt_id=uuid4().hex))
    return ReplicateReport(
        base_run_id=base.run_id, replicates=ReplicateSet(results),
        seed_mode=seed_mode, timeout_s=timeout_s,
    )

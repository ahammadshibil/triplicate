"""Results of a single pinned run.

A result is only meaningful attached to the manifest that produced it. Keeping
them together is what makes a divergence attributable rather than anecdotal.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from triplicate.manifest import Manifest

Status = Literal["ok", "timeout", "error"]


@dataclass(frozen=True)
class RunResult:
    """One execution of one manifest.

    `output` is whatever the model returned, unparsed. Interpretation belongs to
    the metric extractor, not here — this layer stays agnostic about whether it
    is holding an RMSD, a binding affinity, or a structure.
    """

    manifest: Manifest
    status: Status
    duration_s: float
    output: dict[str, Any] | None = None
    stderr: str = ""
    # Execution identity is separate from the content-addressed manifest.
    attempt_id: str | None = None

    def __post_init__(self) -> None:
        if self.status == "ok" and self.output is None:
            raise ValueError("a successful run must carry output")
        if self.duration_s < 0:
            raise ValueError(f"duration cannot be negative, got {self.duration_s}")

    @property
    def run_id(self) -> str:
        return self.manifest.run_id

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def write(self, path: str | Path) -> None:
        payload = {
            "run_id": self.run_id,
            "manifest": asdict(self.manifest),
            "status": self.status,
            "duration_s": self.duration_s,
            "output": self.output,
            "stderr": self.stderr,
        }
        if self.attempt_id is not None:
            payload["attempt_id"] = self.attempt_id
        Path(path).write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def read(cls, path: str | Path) -> RunResult:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        manifest_data = payload["manifest"]
        manifest_data.pop("schema_version", None)
        manifest = Manifest(**manifest_data)
        if manifest.run_id != payload["run_id"]:
            raise ValueError(
                f"run_id {payload['run_id']} does not match its manifest "
                f"({manifest.run_id}) — the record has been altered"
            )
        return cls(
            manifest=manifest,
            status=payload["status"],
            duration_s=payload["duration_s"],
            output=payload["output"],
            stderr=payload.get("stderr", ""),
            attempt_id=payload.get("attempt_id"),
        )


@dataclass(frozen=True)
class ReplicateSet:
    """Every run of one input, held together."""

    results: list[RunResult] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len({r.attempt_id or r.run_id for r in self.results}) != len(self.results):
            raise ValueError("a replicate set cannot contain the same run twice")

    @property
    def succeeded(self) -> list[RunResult]:
        return [r for r in self.results if r.ok]

    @property
    def failed(self) -> list[RunResult]:
        return [r for r in self.results if not r.ok]

    def metrics(self, extract) -> list[float]:
        """Pull one comparable number out of each successful run.

        Failed runs are dropped rather than substituted. A timeout is not a
        value, and imputing one would fabricate agreement that did not happen.
        """
        return [float(extract(r.output)) for r in self.succeeded]

"""Private repeatability records for claim labels and an offline test case."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from triplicate.executor import ReplicateReport, run_replicates
from triplicate.manifest import Manifest, replicate_manifests, sha256_text
from triplicate.result import RunResult


def label_exchange(
    report: ReplicateReport, claim_id: str, claim_text: str
) -> dict[str, Any]:
    """Export all attempts. Compare consecutive successful labels across failures."""
    results = report.replicates.results
    if not claim_id.strip() or not claim_text.strip() or not results:
        raise ValueError("a claim and its attempts are required")
    base = results[0].manifest
    if base.input_sha256 != sha256_text(claim_text) or base.run_id != report.base_run_id:
        raise ValueError("claim or base manifest does not match the report")
    expected = replicate_manifests(base, report.n_requested, seed_mode=report.seed_mode)
    attempts = []
    changes = []
    previous = None
    for result, manifest in zip(results, expected, strict=True):
        if not result.attempt_id or result.run_id != manifest.run_id:
            raise ValueError("attempt ID or pinned configuration mismatch")
        label = None
        if result.ok:
            label = (result.output or {}).get("label")
            if label not in ("supports", "contradicts", "insufficient"):
                raise ValueError("expected a valid claim label")
            if previous and previous[1] != label:
                changes.append({
                    "from_attempt_id": previous[0], "to_attempt_id": result.attempt_id,
                    "from_label": previous[1], "to_label": label,
                })
            previous = result.attempt_id, label
        attempts.append({
            "attempt_id": result.attempt_id, "run_id": result.run_id,
            "seed": manifest.seed, "status": result.status, "label": label,
        })
    return {
        "schema_version": "ac.attempts.v1",
        "visibility": "private",
        "claim_id": claim_id,
        "claim_text": claim_text,
        "config": {
            "seed_mode": report.seed_mode,
            "timeout_s": report.timeout_s,
            "base_manifest": asdict(base),
        },
        "attempts": attempts,
        "totals": {
            "requested": report.n_requested, "succeeded": report.n_succeeded,
            "failed": report.n_requested - report.n_succeeded,
        },
        "label_changes": changes,
    }


class FixtureWorker:
    """Replay scripted outcomes in order, including one synthetic timeout."""

    script = ("supports", "timeout", "contradicts")

    def __init__(self) -> None:
        self.outcomes = iter(self.script)

    def run(self, manifest: Manifest, timeout_s: float) -> RunResult:
        outcome = next(self.outcomes)
        if outcome == "timeout":
            return RunResult(manifest, "timeout", timeout_s)
        return RunResult(manifest, "ok", 0, output={"label": outcome})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed-mode", choices=("fixed", "varying"), default="fixed")
    args = parser.parse_args()
    claim = "The picking error rate fell by 40%."
    worker = FixtureWorker()
    base = Manifest(
        model="scripted-label-fixture", model_version="1", weights_sha256="",
        container_digest="", seed=7, input_sha256=sha256_text(claim),
        extra={"script": list(worker.script)},
    )
    report = run_replicates(
        worker, base, n=len(worker.script), timeout_s=2, seed_mode=args.seed_mode
    )
    exchange = label_exchange(report, "tray-errors", claim)
    args.out.write_text(json.dumps(exchange, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

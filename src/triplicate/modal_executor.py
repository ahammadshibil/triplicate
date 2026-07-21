"""Modal-backed executor: one container per run.

Isolation here is structural rather than cooperative. Each run gets its own
container, so there is no namespace to leak through and no host environment to
read credentials out of. The timeout belongs to Modal, which kills the
container; the workload is never asked to stop itself.

Requires `modal` and live credentials. Import is deferred so the rest of the
package works without either.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from triplicate.manifest import Manifest
from triplicate.result import RunResult

# Modal reports a timeout kill by raising this; the name is checked rather than
# the class so a version bump in Modal's exception hierarchy surfaces as a
# normal error instead of being silently swallowed as a timeout.
_TIMEOUT_EXC_NAMES = {"FunctionTimeoutError", "TimeoutError"}


@dataclass
class ModalExecutor:
    """Runs each manifest in its own container.

    `predict` is a Modal Function that accepts the manifest's canonical JSON and
    returns a JSON-serializable dict. It must verify weights against
    `weights_sha256` and seed every RNG it touches from `seed` — this side of
    the boundary can pin what is requested but cannot enforce what the
    workload does with it.
    """

    predict: Any
    gpu: str = "A100"

    def run(self, manifest: Manifest, timeout_s: float = 600.0) -> RunResult:
        started = time.monotonic()
        try:
            output = self.predict.remote(manifest.canonical_json())
        except Exception as exc:  # noqa: BLE001 - classified below, not swallowed
            elapsed = time.monotonic() - started
            status = "timeout" if type(exc).__name__ in _TIMEOUT_EXC_NAMES else "error"
            return RunResult(
                manifest=manifest,
                status=status,
                duration_s=elapsed,
                stderr=f"{type(exc).__name__}: {exc}",
            )

        elapsed = time.monotonic() - started
        if not isinstance(output, dict):
            return RunResult(
                manifest=manifest,
                status="error",
                duration_s=elapsed,
                stderr=f"expected a dict from the workload, got {type(output).__name__}",
            )
        return RunResult(
            manifest=manifest, status="ok", duration_s=elapsed, output=output
        )


def build_app(
    name: str,
    container_digest: str,
    workload: Callable[[str], dict[str, Any]],
    gpu: str = "A100",
    timeout_s: int = 600,
    weights_volume: str | None = None,
    weights_mount: str = "/weights",
):
    """Wire a workload into a Modal app pinned to an immutable image digest.

    Returns `(app, predict)`. Kept as a builder rather than module-level
    decorators so the image digest comes from the manifest instead of being
    frozen at import time.
    """
    import modal

    if not container_digest.startswith("sha256:"):
        raise ValueError(
            f"container_digest must be an immutable digest, got {container_digest!r}"
        )

    app = modal.App(name)
    image = modal.Image.from_registry(container_digest)
    volumes = (
        {weights_mount: modal.Volume.from_name(weights_volume, create_if_missing=False)}
        if weights_volume
        else {}
    )

    @app.function(image=image, gpu=gpu, timeout=timeout_s, volumes=volumes)
    def predict(manifest_json: str) -> dict[str, Any]:
        return workload(manifest_json)

    return app, predict

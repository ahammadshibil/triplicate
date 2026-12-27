"""Provenance manifests for model runs.

A manifest pins everything that determines a result: model, weights, seed,
container, input. Two runs with the same manifest hash should produce the same
output. When they do not, that divergence is the finding.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = 1
SeedMode = Literal["varying", "fixed"]


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Hash a file's contents. Used for weights, which are too large to inline."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Manifest:
    """Everything required to reproduce a single model run.

    `container_digest` should be an immutable image digest (sha256:...), never a
    mutable tag such as `latest` — a tag silently changes what ran.
    """

    model: str
    model_version: str
    weights_sha256: str
    container_digest: str
    seed: int
    input_sha256: str
    extra: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.container_digest and not self.container_digest.startswith("sha256:"):
            raise ValueError(
                f"container_digest must be an immutable digest, got {self.container_digest!r}. "
                "Mutable tags make runs unreproducible."
            )

    def canonical_json(self) -> str:
        """Stable serialization. Key order and separators are fixed so the hash
        depends only on content."""
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @property
    def run_id(self) -> str:
        """Content address of this manifest. Identical inputs give identical ids."""
        return sha256_text(self.canonical_json())

    def write(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(asdict(self), sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def read(cls, path: str | Path) -> Manifest:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        version = data.pop("schema_version", 0)
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"manifest schema v{version} cannot be read by v{SCHEMA_VERSION}"
            )
        return cls(**data, schema_version=version)


def replicate_manifests(
    base: Manifest, n: int, *, seed_mode: SeedMode = "varying"
) -> list[Manifest]:
    """Vary the seed by default, or hold it fixed to test repeatability.

    This is the core experiment: hold everything else fixed, vary the seed, and
    measure how far the outputs spread. Wan et al. (arXiv:2603.05532) saw
    predicted affinities move up to ~1.5 kcal/mol between repeated runs without
    identifying a cause; the equivalent question for poses is unmeasured. Either
    is only answerable when every other variable is pinned.
    """
    if n < 2:
        raise ValueError("a replicate set needs at least 2 runs")
    if seed_mode not in ("varying", "fixed"):
        raise ValueError("seed_mode must be varying or fixed")
    return [
        Manifest(
            model=base.model,
            model_version=base.model_version,
            weights_sha256=base.weights_sha256,
            container_digest=base.container_digest,
            seed=base.seed + i if seed_mode == "varying" else base.seed,
            input_sha256=base.input_sha256,
            extra=dict(base.extra),
        )
        for i in range(n)
    ]

"""Boltz-2 workload — runs inside the container, not on the host.

Contract with the executor: take a manifest's canonical JSON, seed everything
from it, verify the weights it pins, run one prediction, return a plain dict.

The executor pins what is *requested*. Only this side can enforce what the
workload actually does with it, which is why seeding and weight verification
live here rather than in the caller.

Not exercised in CI — needs Boltz, weights and a GPU.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from triplicate.executor import verify_weights


def seed_everything(seed: int) -> None:
    """Pin every RNG Boltz might reach for, plus cuDNN's algorithm choice.

    Without the determinism flags a fixed seed still leaves cuDNN free to select
    different kernels between runs, which reintroduces exactly the variance
    being measured.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def resolve_weights(cache_dir: str | Path | None = None) -> Path:
    """Locate the checkpoint to verify.

    Read from the environment rather than the manifest on purpose. A mount path
    is a property of the machine, not of the experiment — putting it in the
    manifest would change the run id when the same experiment is run somewhere
    else, which is exactly what a content address should not do.

    Globs rather than assuming a filename, and refuses to choose when several
    checkpoints are present: silently verifying the wrong one would be worse
    than failing.
    """
    named = os.environ.get("BOLTZ_WEIGHTS")
    if named:
        path = Path(named)
        if not path.is_file():
            raise FileNotFoundError(f"BOLTZ_WEIGHTS points at {path}, which is not a file")
        return path

    root = Path(cache_dir or os.environ.get("BOLTZ_CACHE", "/weights"))
    if not root.is_dir():
        raise FileNotFoundError(
            f"weights directory {root} does not exist. Mount the weights volume "
            f"or set BOLTZ_CACHE."
        )
    checkpoints = sorted(root.rglob("*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(f"no .ckpt found under {root}")
    if len(checkpoints) > 1:
        names = ", ".join(c.name for c in checkpoints)
        raise ValueError(
            f"{len(checkpoints)} checkpoints under {root} ({names}); "
            f"set BOLTZ_WEIGHTS to name the one this manifest pins"
        )
    return checkpoints[0]


def parse_ligand_coords(cif_path: str | Path) -> list[tuple[float, float, float]]:
    """Heavy-atom coordinates of the ligand, in file order.

    Reads the mmCIF atom_site loop directly rather than pulling in a parser —
    the fields needed are few and fixed, and a dependency-free package is easier
    to pin. Hydrogens are skipped: Boltz does not place them meaningfully and
    including them would dilute the RMSD.
    """
    lines = Path(cif_path).read_text(encoding="utf-8").splitlines()
    columns: dict[str, int] = {}
    coords: list[tuple[float, float, float]] = []
    in_loop = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("_atom_site."):
            columns[stripped.split(".", 1)[1]] = len(columns)
            in_loop = True
            continue
        if not in_loop:
            continue
        if stripped.startswith("#") or not stripped:
            if coords:
                break
            in_loop = False
            columns = {}
            continue

        fields = stripped.split()
        if len(fields) < len(columns):
            continue
        try:
            group = fields[columns["group_PDB"]]
            element = fields[columns["type_symbol"]]
            if group != "HETATM" or element == "H":
                continue
            coords.append(
                (
                    float(fields[columns["Cartn_x"]]),
                    float(fields[columns["Cartn_y"]]),
                    float(fields[columns["Cartn_z"]]),
                )
            )
        except (KeyError, IndexError, ValueError):
            continue

    if not coords:
        raise ValueError(f"no ligand heavy atoms found in {cif_path}")
    return coords


def run(manifest_json: str) -> dict[str, Any]:
    """Entry point handed to `build_app`.

    Returns coordinates rather than a scalar. Collapsing a pose to one number
    inside the container would throw away the ability to ask a different
    question of the same run later.
    """
    manifest = json.loads(manifest_json)
    seed = int(manifest["seed"])
    extra = manifest.get("extra", {})

    verify_weights(resolve_weights(), manifest["weights_sha256"])
    seed_everything(seed)

    input_yaml = extra.get("input_yaml")
    if not input_yaml:
        raise ValueError("manifest.extra must carry 'input_yaml' for the Boltz workload")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        target = tmp_path / "input.yaml"
        target.write_text(input_yaml, encoding="utf-8")
        out_dir = tmp_path / "out"

        command = [
            "boltz", "predict", str(target),
            "--out_dir", str(out_dir),
            "--seed", str(seed),
            "--diffusion_samples", str(extra.get("diffusion_samples", 1)),
            "--recycling_steps", str(extra.get("recycling_steps", 3)),
            "--output_format", "mmcif",
        ]
        completed = subprocess.run(
            command, capture_output=True, text=True, check=False
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"boltz exited {completed.returncode}: {completed.stderr[-2000:]}"
            )

        structures = sorted(out_dir.rglob("*_model_0.cif"))
        if not structures:
            raise RuntimeError(f"boltz produced no structure under {out_dir}")

        coords = parse_ligand_coords(structures[0])
        confidence = _read_sidecar(structures[0], "confidence")
        affinity = _read_sidecar(structures[0], "affinity")

    return {
        "seed": seed,
        "ligand_coords": coords,
        "n_ligand_atoms": len(coords),
        "confidence": confidence,
        "affinity": affinity,
    }


def _read_sidecar(structure_path: Path, kind: str) -> dict[str, Any] | None:
    """Boltz writes confidence and affinity as JSON next to the structure.

    Absence is returned as None rather than raised: affinity is only produced
    when the input requests it, and a missing file is not a failed run.
    """
    candidates = list(structure_path.parent.glob(f"{kind}_*.json"))
    if not candidates:
        return None
    try:
        return json.loads(candidates[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

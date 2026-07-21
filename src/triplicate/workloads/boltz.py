"""Boltz-2 workload — runs inside the container, not on the host.

Contract with the executor: take a manifest's canonical JSON, seed everything
from it, verify the weights it pins, run one prediction, return a plain dict.

The executor pins what is *requested*. Only this side can enforce what the
workload actually does with it, which is why seeding and weight verification
live here rather than in the caller.

Output layout, read off boltz's BoltzWriter rather than assumed:

    <out_dir>/.../<record_id>/<record_id>_model_<rank>.cif
    <out_dir>/.../<record_id>/confidence_<record_id>_model_<rank>.json
    <out_dir>/.../<record_id>/affinity_<record_id>.json

`rank` orders models by confidence descending, so model_0 is the most
confident one rather than the first diffusion sample.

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


def tokenize_cif_row(line: str) -> list[str]:
    """Split a CIF data row, respecting quoting.

    Naive whitespace splitting silently corrupts rows containing quoted values
    with spaces — a real case, since atom names like 'C 2' are quoted by the
    writer. The corrupted row then fails to parse as a float and, if skipped,
    disappears an atom without anyone noticing.
    """
    tokens: list[str] = []
    i, n = 0, len(line)
    while i < n:
        if line[i].isspace():
            i += 1
            continue
        if line[i] in "'\"":
            quote = line[i]
            i += 1
            start = i
            # A quote only closes when followed by whitespace or end of line.
            while i < n and not (line[i] == quote and (i + 1 >= n or line[i + 1].isspace())):
                i += 1
            tokens.append(line[start:i])
            i += 1
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def parse_ligand_coords(
    cif_path: str | Path, asym_id: str | None = None
) -> list[tuple[float, float, float]]:
    """Heavy-atom coordinates of one ligand chain, in file order.

    Hydrogens are excluded — Boltz does not place them meaningfully and they
    would dilute the RMSD.

    A structure can hold several hetero chains: the ligand of interest plus
    ions, cofactors or crystallisation additives. Merging them would let a
    static ion mask a ligand that moved, so when more than one is present this
    refuses to guess and `asym_id` must name the one to measure.

    Malformed rows are fatal rather than skipped. The file is machine-written,
    so a row this cannot read means the parser is wrong — and quietly dropping
    atoms changes the RMSD without changing anything visible.
    """
    lines = Path(cif_path).read_text(encoding="utf-8").splitlines()
    columns: dict[str, int] = {}
    by_chain: dict[str, list[tuple[float, float, float]]] = {}
    in_loop = False

    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("_atom_site."):
            columns[stripped.split(".", 1)[1]] = len(columns)
            in_loop = True
            continue
        if not in_loop:
            continue
        if not stripped or stripped.startswith(("#", "loop_", "_", "data_")):
            if by_chain:
                break
            in_loop, columns = False, {}
            continue

        fields = tokenize_cif_row(stripped)
        if len(fields) != len(columns):
            raise ValueError(
                f"{cif_path}:{number} has {len(fields)} values for "
                f"{len(columns)} columns"
            )

        missing = {"group_PDB", "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z"} - set(columns)
        if missing:
            raise ValueError(f"{cif_path} atom_site loop lacks {sorted(missing)}")

        if fields[columns["group_PDB"]] != "HETATM":
            continue
        if fields[columns["type_symbol"]].upper() == "H":
            continue

        chain = fields[columns["label_asym_id"]] if "label_asym_id" in columns else ""
        try:
            point = (
                float(fields[columns["Cartn_x"]]),
                float(fields[columns["Cartn_y"]]),
                float(fields[columns["Cartn_z"]]),
            )
        except ValueError as exc:
            raise ValueError(f"{cif_path}:{number} has unreadable coordinates") from exc
        by_chain.setdefault(chain, []).append(point)

    if not by_chain:
        raise ValueError(f"no ligand heavy atoms found in {cif_path}")

    if asym_id is not None:
        if asym_id not in by_chain:
            raise ValueError(
                f"no hetero chain {asym_id!r} in {cif_path}; "
                f"found {sorted(by_chain)}"
            )
        return by_chain[asym_id]

    if len(by_chain) > 1:
        sizes = ", ".join(f"{k} ({len(v)} atoms)" for k, v in sorted(by_chain.items()))
        raise ValueError(
            f"{cif_path} has {len(by_chain)} hetero chains: {sizes}. "
            f"Name one via asym_id — merging them would let a static ion "
            f"conceal a ligand that moved."
        )
    return next(iter(by_chain.values()))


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

        # model_0 is the highest-confidence model, not the first diffusion
        # sample — the writer ranks by confidence descending.
        coords = parse_ligand_coords(structures[0], extra.get("ligand_asym_id"))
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


def _cli() -> int:
    """Subprocess entry point used by LocalExecutor.

    The payload goes to stdout behind a marker because Boltz, PyTorch Lightning
    and tqdm all write there too; the marker is what lets the caller find the
    result in the noise.
    """
    import sys

    from triplicate.local_executor import RESULT_MARKER

    if len(sys.argv) != 2:
        print("usage: python -m triplicate.workloads.boltz '<manifest-json>'",
              file=sys.stderr)
        return 2
    try:
        payload = run(sys.argv[1])
    except Exception as exc:  # surfaced to the parent via exit code + stderr
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(RESULT_MARKER)
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

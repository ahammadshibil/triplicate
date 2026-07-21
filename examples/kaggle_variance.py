"""End-to-end replicate run on a single GPU box (Kaggle, Colab, workstation).

Same experiment as 3clpro_variance.py without the container layer: install
Boltz, run one input N times varying only the seed, report how far the poses
land apart.

What this does and does not establish. It measures run-to-run variance on one
machine with one set of weights, which is the actual question. It does not
establish portability — there is no image digest outside a container, so the
environment is recorded by package versions instead (see environment_digest).
A divergence found here is real; a convergence found here does not promise the
same on other hardware.

On Kaggle: enable GPU and internet, then

    !git clone -q https://github.com/ahammadshibil/triplicate.git
    %cd triplicate
    !pip install -q boltz==2.0.0 -e .
    !python examples/kaggle_variance.py --smiles "<X77 or your own>" --n 3

Clone rather than `pip install git+...`: the wheel ships only the package, so
an install alone gives you the library without this script or the sequence file
it defaults to.

Boltz requires Python >=3.10,<3.13. Weights download on first use (several GB);
the script hashes whatever Boltz fetched and pins that, so every replicate is
verified against the same file.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from triplicate.executor import run_replicates
from triplicate.geometry import max_pairwise_rmsd, pairwise_rmsds
from triplicate.local_executor import LocalExecutor, environment_digest
from triplicate.manifest import Manifest, sha256_file, sha256_text
from triplicate.workloads.boltz import resolve_weights

INPUT_YAML = """\
version: 1
sequences:
  - protein:
      id: A
      sequence: {sequence}
  - ligand:
      id: B
      smiles: "{smiles}"
properties:
  - affinity:
      binder: B
"""


def installed_versions() -> dict[str, str]:
    """Record what actually determines the result."""
    versions = {"python": sys.version.split()[0]}
    for package in ("boltz", "torch", "numpy"):
        try:
            module = __import__(package)
            versions[package] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[package] = "absent"
    return versions


def warm_weights(cache: Path | None) -> Path:
    """Ensure the checkpoint is on disk, then return it.

    Boltz downloads weights on first prediction. Doing that inside a replicate
    would put a multi-gigabyte download inside a timed run and charge it to the
    first seed's duration.
    """
    try:
        return resolve_weights(cache)
    except (FileNotFoundError, ValueError):
        pass

    print("weights not found; triggering download via `boltz predict --help`...")
    subprocess.run(["boltz", "--help"], capture_output=True, check=False)
    return resolve_weights(cache)


def read_single_record(path: Path) -> str:
    records: list[list[str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            records.append([])
        elif records and line.strip():
            records[-1].append(line.strip())
    if not records:
        raise ValueError(f"{path} contains no FASTA records")
    return "".join(records[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smiles", required=True, help="ligand SMILES; verify it against its source"
    )
    parser.add_argument(
        "--fasta",
        type=Path,
        default=Path(__file__).parent / "data" / "3clpro_6lu7.fasta",
    )
    parser.add_argument("--n", type=int, default=3, help="replicates")
    parser.add_argument("--cache", type=Path, default=None, help="Boltz weight cache")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--recycling-steps", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()

    if not args.fasta.exists():
        parser.error(f"sequence file not found: {args.fasta}")
    sequence = read_single_record(args.fasta)

    versions = installed_versions()
    print("environment:", ", ".join(f"{k}={v}" for k, v in sorted(versions.items())))
    if versions.get("boltz") == "absent":
        parser.error("boltz is not installed: pip install boltz==2.0.0")

    checkpoint = warm_weights(args.cache)
    weights_sha = sha256_file(checkpoint)
    print(f"weights:     {checkpoint.name}  {weights_sha[:16]}...")

    input_yaml = INPUT_YAML.format(sequence=sequence, smiles=args.smiles)
    base = Manifest(
        model="boltz",
        model_version=versions.get("boltz", "unknown"),
        weights_sha256=weights_sha,
        container_digest=environment_digest(**versions),
        seed=0,
        input_sha256=sha256_text(input_yaml),
        extra={
            "input_yaml": input_yaml,
            "diffusion_samples": 1,
            "recycling_steps": args.recycling_steps,
            "ligand_asym_id": "B",
        },
    )
    print(f"base run id: {base.run_id[:16]}")
    print(f"running {args.n} replicates, seeds 0..{args.n - 1}\n")

    report = run_replicates(LocalExecutor(), base, n=args.n, timeout_s=args.timeout)

    args.out.mkdir(parents=True, exist_ok=True)
    for result in report.replicates.results:
        result.write(args.out / f"{result.run_id[:16]}.json")

    print(f"\n{report.n_succeeded}/{report.n_requested} replicates succeeded")
    for failure in report.replicates.failed:
        print(f"  seed {failure.manifest.seed}: {failure.status}")
        print(f"    {failure.stderr[:500]}")

    successful = report.replicates.succeeded
    if len(successful) < 2:
        print("\nfewer than 2 runs survived; nothing to compare")
        return 1

    poses = [[tuple(a) for a in r.output["ligand_coords"]] for r in successful]
    counts = {len(p) for p in poses}
    if len(counts) != 1:
        print(f"\nligand atom counts differ across runs: {sorted(counts)}")
        print("poses are not comparable atom-for-atom")
        return 1

    rmsds = pairwise_rmsds(poses)
    worst = max_pairwise_rmsd(poses)
    durations = [r.duration_s for r in successful]

    print(f"\natoms per pose  {counts.pop()}")
    print(f"duration        {min(durations):.0f}-{max(durations):.0f}s")
    print(f"pairwise RMSD   n={len(rmsds)}  min={min(rmsds):.3f}  max={worst:.3f} A")

    affinities = [
        r.output["affinity"]["affinity_pred_value"]
        for r in successful
        if r.output.get("affinity")
    ]
    if len(affinities) >= 2:
        print(f"affinity        {min(affinities):.3f} to {max(affinities):.3f} "
              f"(spread {max(affinities) - min(affinities):.3f})")

    (args.out / "summary.json").write_text(
        json.dumps(
            {
                "base_run_id": base.run_id,
                "environment": versions,
                "weights_sha256": weights_sha,
                "n_requested": report.n_requested,
                "n_succeeded": report.n_succeeded,
                "max_pairwise_rmsd": worst,
                "pairwise_rmsds": rmsds,
                "affinities": affinities,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    if worst == 0.0:
        print("BIT-IDENTICAL — the seed fully determines the output on this machine")
    elif worst > 2.0:
        print(f"DIVERGENT — worst pair {worst:.2f} A, past the 2 A docking threshold")
    else:
        print(f"variable but bounded — worst pair {worst:.2f} A")
    return 0


if __name__ == "__main__":
    sys.exit(main())

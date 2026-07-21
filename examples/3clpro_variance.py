"""Reproduce the run-to-run pose instability reported for Boltz-2.

Target: SARS-CoV-2 main protease (3CLPro), one of the two targets Wan, Zhang,
Xue and Coveney used in arXiv:2603.05532.

They measured run-to-run reproducibility for affinity only: re-running 793
ligands gave a Pearson of 0.913, but absolute differences reached ~1.5 kcal/mol,
which they did not account for. Their RMSDs are against experimental structures,
not between runs.

So the question here is one they did not ask: holding model, weights, container
and input fixed and varying only the seed, how far apart do the poses land?

Requires Modal credentials, a GPU, and a Boltz-2 container digest. Nothing in
this file has been run — see the README's status section.

    python examples/3clpro_variance.py --digest sha256:... --n 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from triplicate.executor import run_replicates
from triplicate.geometry import max_pairwise_rmsd, pairwise_rmsds
from triplicate.manifest import Manifest, sha256_text
from triplicate.modal_executor import ModalExecutor, build_app
from triplicate.workloads import boltz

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

# No default ligand. See examples/data/ligands.md for a verified non-covalent
# choice (X77, PDB 6W63) and the provenance behind it.
#
# Choosing one is a scientific decision, not a convenience:
# most potent 3CLPro inhibitors (nirmatrelvir, N3, GC376) are covalent, and a
# covalent warhead makes a poor subject for a pose-variance measurement because
# the bond constrains placement in ways the model does not represent. Pass a
# SMILES you have verified against its source — a wrong string here produces
# confident, meaningless numbers.


def read_single_record(path: Path) -> str:
    """First sequence record only.

    RCSB FASTA downloads carry every entity in the structure, ligands included.
    Concatenating them would silently splice an inhibitor onto the protease.
    """
    records: list[tuple[str, list[str]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            records.append((line, []))
        elif records and line.strip():
            records[-1][1].append(line.strip())

    if not records:
        raise ValueError(f"{path} contains no FASTA records")
    if len(records) > 1:
        dropped = ", ".join(r[0].split("|")[0].lstrip(">") for r in records[1:])
        print(f"note: {path.name} has {len(records)} records; using the first, "
              f"ignoring {dropped}", file=sys.stderr)
    return "".join(records[0][1])


def build_manifest(sequence: str, smiles: str, digest: str, weights_sha: str) -> Manifest:
    input_yaml = INPUT_YAML.format(sequence=sequence, smiles=smiles)
    return Manifest(
        model="boltz",
        model_version="2.0.0",
        weights_sha256=weights_sha,
        container_digest=digest,
        seed=0,
        input_sha256=sha256_text(input_yaml),
        extra={
            "input_yaml": input_yaml,
            "diffusion_samples": 1,
            "recycling_steps": 3,
            "ligand_asym_id": "B",  # matches the ligand id in INPUT_YAML
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--digest", required=True, help="immutable image digest")
    parser.add_argument("--weights-sha256", required=True)
    parser.add_argument(
        "--fasta",
        type=Path,
        default=Path(__file__).parent / "data" / "3clpro_6lu7.fasta",
        help="protein sequence (default: 3CLPro chain A from PDB 6LU7)",
    )
    parser.add_argument(
        "--smiles", required=True, help="ligand SMILES; verify it against its source"
    )
    parser.add_argument("--n", type=int, default=5, help="replicates")
    parser.add_argument(
        "--weights-volume",
        required=True,
        help="Modal volume holding the checkpoint; mounted read-only at /weights",
    )
    parser.add_argument("--gpu", default="A100")
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()

    if not args.fasta.exists():
        parser.error(f"sequence file not found: {args.fasta}")
    sequence = read_single_record(args.fasta)

    base = build_manifest(sequence, args.smiles, args.digest, args.weights_sha256)
    app, predict = build_app(
        name="triplicate-3clpro",
        container_digest=args.digest,
        workload=boltz.run,
        gpu=args.gpu,
        timeout_s=int(args.timeout),
        weights_volume=args.weights_volume,
    )

    with app.run():
        report = run_replicates(
            ModalExecutor(predict=predict, gpu=args.gpu),
            base,
            n=args.n,
            timeout_s=args.timeout,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    for result in report.replicates.results:
        result.write(args.out / f"{result.run_id[:16]}.json")

    print(f"base run id     {report.base_run_id[:16]}")
    print(f"replicates      {report.n_succeeded}/{report.n_requested} succeeded")
    if not report.complete:
        print("INCOMPLETE — statistics below cover only the successful runs")
    for failure in report.replicates.failed:
        print(f"  seed {failure.manifest.seed}: {failure.status} — {failure.stderr[:120]}")

    successful = report.replicates.succeeded
    if len(successful) < 2:
        print("\nfewer than 2 runs survived; nothing to compare")
        return 1

    poses = [[tuple(atom) for atom in r.output["ligand_coords"]] for r in successful]
    atom_counts = {len(p) for p in poses}
    if len(atom_counts) != 1:
        print(f"\nligand atom counts differ across runs: {sorted(atom_counts)}")
        print("poses are not comparable atom-for-atom; investigate before proceeding")
        return 1

    rmsds = pairwise_rmsds(poses)
    worst = max_pairwise_rmsd(poses)
    print(f"\npairwise RMSD   n={len(rmsds)}  min={min(rmsds):.2f}  max={worst:.2f} A")

    affinities = [
        r.output["affinity"]["affinity_pred_value"]
        for r in successful
        if r.output.get("affinity")
    ]
    if len(affinities) >= 2:
        print(f"affinity        {min(affinities):.2f} to {max(affinities):.2f}")

    summary = {
        "base_run_id": report.base_run_id,
        "n_requested": report.n_requested,
        "n_succeeded": report.n_succeeded,
        "max_pairwise_rmsd": worst,
        "pairwise_rmsds": rmsds,
        "affinities": affinities,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # 2 A is the conventional docking-accuracy threshold. It normally compares a
    # prediction against a crystal structure; between two runs of one model it is
    # a weaker test, which is what would make failing it interesting.
    print(
        f"\n{'DIVERGENT' if worst > 2.0 else 'stable'} at the 2 A threshold "
        f"(worst pair {worst:.2f} A)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

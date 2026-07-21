"""Pose comparison across replicates.

Deliberately no superposition. Two docked poses are already expressed in the
same receptor frame, so aligning them before comparison would rotate away the
very disagreement being measured — a ligand placed in the wrong pocket would
superpose onto the right one and score well. Compare where the atoms actually
landed.

Pure Python and dependency-free on purpose: replicate sets are small (a handful
of runs, tens to hundreds of ligand atoms), and a tool that argues for pinning
dependencies is better off having none to pin.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Sequence

Point = tuple[float, float, float]
Pose = Sequence[Point]


def rmsd(a: Pose, b: Pose) -> float:
    """Root-mean-square deviation between two poses, atom order matched.

    Assumes the two poses list the same atoms in the same order — true for
    repeated runs of one model on one input, which is the only case this is for.
    """
    if len(a) != len(b):
        raise ValueError(f"poses have {len(a)} and {len(b)} atoms; cannot compare")
    if not a:
        raise ValueError("cannot compute RMSD of an empty pose")
    total = sum(
        (ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2
        for (ax, ay, az), (bx, by, bz) in zip(a, b)
    )
    return math.sqrt(total / len(a))


def pairwise_rmsds(poses: Sequence[Pose]) -> list[float]:
    """Every pose against every other. n*(n-1)/2 values."""
    if len(poses) < 2:
        raise ValueError("need at least 2 poses to compare")
    return [rmsd(a, b) for a, b in combinations(poses, 2)]


def max_pairwise_rmsd(poses: Sequence[Pose]) -> float:
    """The widest disagreement in a replicate set.

    The headline number for run-to-run instability. Reported as a maximum rather
    than a mean because one run landing in a different pocket is a
    reproducibility failure regardless of how tightly the others agree — and a
    mean over many concordant pairs would bury it.
    """
    return max(pairwise_rmsds(poses))

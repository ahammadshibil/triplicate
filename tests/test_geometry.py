import math

import pytest

from triplicate.geometry import max_pairwise_rmsd, pairwise_rmsds, rmsd


def test_identical_poses_have_zero_rmsd():
    pose = [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)]
    assert rmsd(pose, pose) == 0.0


def test_rmsd_of_uniform_shift_equals_the_shift():
    a = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    b = [(3.0, 0.0, 0.0), (4.0, 0.0, 0.0)]
    assert rmsd(a, b) == pytest.approx(3.0)


def test_rmsd_is_symmetric():
    a = [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0)]
    b = [(1.0, 1.0, 1.0), (4.0, 0.0, 2.0)]
    assert rmsd(a, b) == pytest.approx(rmsd(b, a))


def test_rmsd_uses_all_three_axes():
    a = [(0.0, 0.0, 0.0)]
    b = [(1.0, 2.0, 2.0)]
    assert rmsd(a, b) == pytest.approx(3.0)  # sqrt(1+4+4)


def test_rmsd_averages_over_atoms():
    # One atom displaced by 2 A, one unmoved: sqrt((4+0)/2).
    a = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
    b = [(2.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
    assert rmsd(a, b) == pytest.approx(math.sqrt(2.0))


def test_translation_is_not_aligned_away():
    """A superposing RMSD would score this 0. That would hide the divergence."""
    a = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
    b = [(9.0, 0.0, 0.0), (10.0, 0.0, 0.0), (11.0, 0.0, 0.0)]
    assert rmsd(a, b) == pytest.approx(9.0)


def test_mismatched_atom_counts_are_rejected():
    with pytest.raises(ValueError, match="cannot compare"):
        rmsd([(0.0, 0.0, 0.0)], [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)])


def test_empty_pose_is_rejected():
    with pytest.raises(ValueError, match="empty pose"):
        rmsd([], [])


def test_pairwise_count_is_n_choose_2():
    poses = [[(float(i), 0.0, 0.0)] for i in range(4)]
    assert len(pairwise_rmsds(poses)) == 6


def test_max_pairwise_finds_the_outlier():
    # Three poses agree closely, the fourth is 12 A away.
    poses = [
        [(0.0, 0.0, 0.0)],
        [(0.1, 0.0, 0.0)],
        [(0.2, 0.0, 0.0)],
        [(12.0, 0.0, 0.0)],
    ]
    assert max_pairwise_rmsd(poses) == pytest.approx(12.0)


def test_max_pairwise_is_zero_for_agreeing_replicates():
    poses = [[(1.0, 2.0, 3.0)]] * 3
    assert max_pairwise_rmsd(poses) == 0.0


def test_single_pose_cannot_be_compared():
    with pytest.raises(ValueError, match="at least 2 poses"):
        pairwise_rmsds([[(0.0, 0.0, 0.0)]])

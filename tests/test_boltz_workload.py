"""Covers the parts of the Boltz workload that do not need Boltz.

The parser and the seeding are pure logic. Actually invoking `boltz predict`
needs weights and a GPU and is not covered here.
"""

import pytest

from triplicate.workloads.boltz import parse_ligand_coords, seed_everything

HEADER = """\
data_prediction
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
"""


def write_cif(tmp_path, rows, name="model_0.cif"):
    path = tmp_path / name
    path.write_text(HEADER + "\n".join(rows) + "\n#\n", encoding="utf-8")
    return path


def test_extracts_only_hetatm_records(tmp_path):
    path = write_cif(
        tmp_path,
        [
            "ATOM   1 N N   MET A 1.0 2.0 3.0",
            "HETATM 2 C C1  LIG B 4.0 5.0 6.0",
            "HETATM 3 O O1  LIG B 7.0 8.0 9.0",
        ],
    )
    assert parse_ligand_coords(path) == [(4.0, 5.0, 6.0), (7.0, 8.0, 9.0)]


def test_hydrogens_are_skipped(tmp_path):
    path = write_cif(
        tmp_path,
        [
            "HETATM 1 C C1 LIG B 1.0 1.0 1.0",
            "HETATM 2 H H1 LIG B 2.0 2.0 2.0",
        ],
    )
    assert parse_ligand_coords(path) == [(1.0, 1.0, 1.0)]


def test_file_order_is_preserved(tmp_path):
    """Atom order must be stable — pose RMSD compares atoms positionally."""
    path = write_cif(
        tmp_path,
        [
            "HETATM 1 C C1 LIG B 3.0 0.0 0.0",
            "HETATM 2 N N1 LIG B 1.0 0.0 0.0",
            "HETATM 3 O O1 LIG B 2.0 0.0 0.0",
        ],
    )
    assert [c[0] for c in parse_ligand_coords(path)] == [3.0, 1.0, 2.0]


def test_negative_coordinates_parse(tmp_path):
    path = write_cif(tmp_path, ["HETATM 1 C C1 LIG B -1.5 -2.5 -3.5"])
    assert parse_ligand_coords(path) == [(-1.5, -2.5, -3.5)]


def test_protein_only_structure_raises(tmp_path):
    path = write_cif(tmp_path, ["ATOM 1 N N MET A 1.0 2.0 3.0"])
    with pytest.raises(ValueError, match="no ligand heavy atoms"):
        parse_ligand_coords(path)


def test_malformed_rows_are_skipped_not_fatal(tmp_path):
    path = write_cif(
        tmp_path,
        [
            "HETATM 1 C C1 LIG B 1.0 1.0 1.0",
            "HETATM 2 C",
            "HETATM 3 C C3 LIG B nan_x 2.0 2.0",
            "HETATM 4 C C4 LIG B 3.0 3.0 3.0",
        ],
    )
    assert parse_ligand_coords(path) == [(1.0, 1.0, 1.0), (3.0, 3.0, 3.0)]


def test_seeding_is_reproducible():
    import random

    seed_everything(42)
    first = [random.random() for _ in range(5)]
    seed_everything(42)
    assert [random.random() for _ in range(5)] == first


def test_different_seeds_diverge():
    import random

    seed_everything(1)
    first = [random.random() for _ in range(5)]
    seed_everything(2)
    assert [random.random() for _ in range(5)] != first

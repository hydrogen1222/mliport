"""Every file format x periodicity x freeze combination reads back faithfully."""

from __future__ import annotations

import numpy as np
import pytest
from ase.constraints import FixAtoms, FixCartesian, FixScaled

from mliport.structure_io import read_structure
from tests.mliport.mliport.structure_matrix_support import (
    CARTESIAN,
    case_id,
    constraint_effect,
    format_cases,
    frozen_masks,
    write_case,
)

CASES = format_cases()


@pytest.mark.parametrize("case", CASES, ids=[case_id(c) for c in CASES])
def test_geometry_pbc_and_constraints_round_trip(tmp_path, case):
    spec, pbc_kind, freeze = case
    path, truth = write_case(tmp_path, spec, pbc_kind, freeze)
    atoms = read_structure(path)

    assert atoms.get_chemical_symbols() == truth.get_chemical_symbols()
    np.testing.assert_array_equal(atoms.pbc, truth.pbc)
    if spec.orientation_free:
        # PDB carries three decimals; CIF stores fractional coordinates modulo
        # one lattice vector.
        tolerance = 5e-3 if spec.name == "pdb" else 1e-4
        np.testing.assert_allclose(
            atoms.cell.cellpar(), truth.cell.cellpar(), atol=tolerance
        )
        if truth.cell.rank == 3:
            delta = atoms.get_scaled_positions(wrap=False) - truth.get_scaled_positions(
                wrap=False
            )
            np.testing.assert_allclose(delta - np.round(delta), 0.0, atol=tolerance)
        return
    np.testing.assert_allclose(atoms.positions, truth.positions, atol=1e-6)
    periodic = np.asarray(truth.pbc)
    np.testing.assert_allclose(
        np.asarray(atoms.cell)[periodic], np.asarray(truth.cell)[periodic], atol=1e-6
    )

    moved_read, forces_read = constraint_effect(atoms)
    moved_truth, forces_truth = constraint_effect(truth)
    np.testing.assert_allclose(moved_read, moved_truth, atol=1e-6)
    np.testing.assert_allclose(forces_read, forces_truth, atol=1e-6)


@pytest.mark.parametrize("case", CASES, ids=[case_id(c) for c in CASES])
def test_constraints_are_canonical(tmp_path, case):
    """One FixAtoms for whole atoms plus at most one constraint per frozen mask.

    Per-atom constraint lists (as produced by ASE's own extXYZ/POSCAR readers)
    are merged so that downstream consumers see the same object structure for
    the same physics, whatever the file format.
    """
    spec, pbc_kind, freeze = case
    if spec.orientation_free:
        pytest.skip("no constraints in this format")
    path, _ = write_case(tmp_path, spec, pbc_kind, freeze)
    atoms = read_structure(path)

    masks = frozen_masks(freeze)
    whole = sorted(i for i, mask in masks.items() if all(mask))
    partial = sorted(i for i, mask in masks.items() if not all(mask))
    expected = []
    if whole:
        expected.append((FixAtoms, whole))
    if partial:
        expected.append(
            (FixCartesian if spec.semantics == CARTESIAN else FixScaled, partial)
        )
    actual = [
        (type(c), sorted(int(i) for i in c.get_indices())) for c in atoms.constraints
    ]
    assert actual == expected

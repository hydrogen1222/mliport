"""Exhaustive runtime matrix: structure x freeze x task domain x calculation.

Contract under test (AGENTS.md rules 2-4): every combination either runs with
the input's PBC, frozen coordinates and electronic state intact, or is refused
with an explicit ``ValueError``.  Nothing may be silently rewritten.

Task domains
  periodic   ``omat`` / ``oc20`` / ``oc25`` / ``odac`` / ``omc`` / ``bulk``
             need full 3D periodicity and a valid cell
  molecular  ``omol`` / ``molecule`` need a nonperiodic structure
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.calculators.emt import EMT
from ase.io import read

from mliport.runners.md import MDRunner
from mliport.runners.optimization import OptimizationRunner
from mliport.runners.singlepoint import SinglePointRunner
from mliport.structure_io import read_structure
from mliport.writers.contcar import ContcarWriter
from tests.mliport.mliport.structure_matrix_support import (
    CARTESIAN,
    case_id,
    constraint_effect,
    format_cases,
    write_case,
)

PERIODIC_TASKS = ("omat", "oc20", "oc25", "odac", "omc", "bulk")
MOLECULAR_TASKS = ("omol", "molecule")
RUNS = ("sp", "opt", "opt_cell", "md_nve", "md_langevin")


class _Wrapper:
    """Minimal ``BaseMLIPCalculator`` stand-in around ASE's EMT."""

    def __init__(self, task: str) -> None:
        self._task = task
        self._calc = EMT()

    def get_calculator(self):
        return self._calc

    @property
    def task(self):
        return self._task

    @property
    def has_stress(self):
        return True

    @property
    def implemented_properties(self):
        return ["energy", "forces", "stress"]

    def info(self):
        return {"model_type": "emt-stub", "task": self._task}


def domain_of(task: str) -> str:
    return "periodic" if task in PERIODIC_TASKS else "molecular"


def gate_allows(pbc_kind: str, task: str) -> bool:
    """The model task fixes the boundary condition; the file must agree."""
    if domain_of(task) == "periodic":
        return pbc_kind == "crystal_3d"
    return pbc_kind in ("isolated", "isolated_boxed")


def run_allows(pbc_kind, freeze, semantics, task, run) -> bool:
    if not gate_allows(pbc_kind, task):
        return False
    if run in ("sp", "opt"):
        return True
    if run == "opt_cell":
        return domain_of(task) == "periodic" and freeze == "none"
    # MD: one whole-atom or one Cartesian-component constraint is validated;
    # fractional (FixScaled) and compound combinations are refused.
    if freeze in ("none", "whole"):
        return True
    return freeze == "partial" and semantics == CARTESIAN


def unique_cases():
    """One representative file per distinct (periodicity, freeze, semantics)."""
    seen, picked = set(), []
    for case in format_cases():
        spec, pbc_kind, freeze = case
        key = (pbc_kind, freeze, None if freeze == "none" else spec.semantics)
        if key not in seen:
            seen.add(key)
            picked.append(case)
    return picked


ALL_CASES = format_cases()
UNIQUE_CASES = unique_cases()


def _build_runner(run: str, task: str, out):
    wrapper = _Wrapper(task)
    common = {"output_dir": out, "verbose": False}
    if run == "sp":
        return SinglePointRunner(wrapper, **common)
    if run in ("opt", "opt_cell"):
        return OptimizationRunner(
            wrapper,
            optimizer="bfgs",
            fmax=1e-4,
            max_steps=3,
            cell_opt=run == "opt_cell",
            **common,
        )
    return MDRunner(
        wrapper,
        ensemble="nve" if run == "md_nve" else "nvt",
        thermostat="langevin",
        temperature=300.0,
        steps=3,
        timestep=1.0,
        pre_relax=False,
        seed=1,
        save_interval=1,
        **common,
    )


def _violates(constraints, reference, positions) -> float:
    """Largest coordinate change the constraints should have prevented."""
    projected = positions.copy()
    for constraint in constraints:
        constraint.adjust_positions(reference, projected)
    return float(np.abs(projected - positions).max())


@pytest.mark.parametrize("task", [*PERIODIC_TASKS, *MOLECULAR_TASKS])
@pytest.mark.parametrize("case", ALL_CASES, ids=[case_id(c) for c in ALL_CASES])
def test_pbc_gate_for_every_file_and_task(tmp_path, case, task):
    spec, pbc_kind, freeze = case
    path, _ = write_case(tmp_path, spec, pbc_kind, freeze)
    atoms = read_structure(path)
    runner = SinglePointRunner(
        _Wrapper(task), output_dir=tmp_path / "out", verbose=False
    )

    if not gate_allows(pbc_kind, task):
        with pytest.raises(ValueError, match="requires"):
            runner._prepare_atoms(atoms)
        return

    prepared = runner._prepare_atoms(atoms)
    np.testing.assert_array_equal(prepared.pbc, atoms.pbc)
    assert len(prepared.constraints) == len(atoms.constraints)
    moved_in, forces_in = constraint_effect(atoms)
    moved_out, forces_out = constraint_effect(prepared)
    np.testing.assert_allclose(
        moved_out - prepared.positions, moved_in - atoms.positions, atol=1e-9
    )
    np.testing.assert_allclose(forces_out, forces_in, atol=1e-9)


@pytest.mark.parametrize("run", list(RUNS))
@pytest.mark.parametrize("task", ["bulk", "molecule"])
@pytest.mark.parametrize("case", UNIQUE_CASES, ids=[case_id(c) for c in UNIQUE_CASES])
def test_calculation_matrix(tmp_path, case, task, run):
    spec, pbc_kind, freeze = case
    path, _ = write_case(tmp_path, spec, pbc_kind, freeze)
    atoms = read_structure(path)
    out = tmp_path / "out"
    expected = run_allows(pbc_kind, freeze, spec.semantics, task, run)

    refusal = None
    try:
        runner = _build_runner(run, task, out)
        prepared_reference = runner._prepare_atoms(atoms)
        results = runner.run(atoms)
    except ValueError as exc:
        refusal = str(exc)
    assert (refusal is None) == expected, (
        refusal or "a refused combination ran silently"
    )
    if refusal is not None:
        return

    constraints = prepared_reference.constraints
    # CONTCAR is written iff POSCAR selective dynamics can carry every freeze,
    # and then it must carry it faithfully; it is never written with a freeze
    # silently lost.
    contcar = out / ("vasp" if run.startswith("md") else "") / "CONTCAR"
    representable = ContcarWriter.carries_constraints(prepared_reference)
    assert contcar.exists() == representable
    if representable and constraints:
        in_contcar = read_structure(contcar)
        moved, forces = constraint_effect(in_contcar)
        expected_moved, expected_forces = constraint_effect(prepared_reference)
        np.testing.assert_allclose(
            moved - in_contcar.positions,
            expected_moved - prepared_reference.positions,
            atol=1e-8,
        )
        np.testing.assert_allclose(forces, expected_forces, atol=1e-8)
    if run == "sp":
        bare = prepared_reference.copy()
        bare.set_constraint()
        bare.calc = EMT()
        np.testing.assert_allclose(
            np.asarray(results["forces"]), bare.get_forces(), atol=1e-9
        )
    elif run in ("opt", "opt_cell"):
        final = read(out / "structure.traj")
        np.testing.assert_array_equal(final.pbc, prepared_reference.pbc)
        assert _violates(constraints, prepared_reference, final.positions) < 1e-8
        moved, forces = constraint_effect(final)
        expected_moved, expected_forces = constraint_effect(prepared_reference)
        np.testing.assert_allclose(
            moved - final.positions,
            expected_moved - prepared_reference.positions,
            atol=1e-8,
        )
        np.testing.assert_allclose(forces, expected_forces, atol=1e-8)
    else:
        frames = read(out / "raw" / "trajectory.traj", index=":")
        assert len(frames) >= 2
        for frame in frames:
            np.testing.assert_array_equal(frame.pbc, prepared_reference.pbc)
            assert _violates(constraints, frames[0], frame.positions) < 1e-8

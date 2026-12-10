"""Every file x periodicity x freeze combination at the other entry points.

Native GPUMD, confsearch, the batch/wizard discovery and NEB endpoint
preparation each have their own acceptance rule; this pins all of them.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mliport.confsearch.errors import ConfsearchPreparationError
from mliport.confsearch.prepare import _fixed_indices, load_frames
from mliport.gpumd.input import build_model_xyz
from mliport.neb.schema import NEBPreparationError
from mliport.neb.workflow import _prepare_endpoint
from mliport.structure_io import discover_structures, read_structure
from mliport.task_folder import _task_folder_structure, create_task_folder
from tests.mliport.mliport.structure_matrix_support import (
    case_id,
    constraint_effect,
    format_cases,
    write_case,
)
from tests.mliport.mliport.test_structure_matrix_run import (
    MOLECULAR_TASKS,
    PERIODIC_TASKS,
    _Wrapper,
    gate_allows,
)

CASES = format_cases()
IDS = [case_id(c) for c in CASES]


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_native_gpumd_needs_full_pbc_cell_and_no_constraints(tmp_path, case):
    spec, pbc_kind, freeze = case
    path, _ = write_case(tmp_path, spec, pbc_kind, freeze)
    atoms = read_structure(path)
    if pbc_kind == "crystal_3d" and freeze == "none":
        assert build_model_xyz(atoms, tmp_path / "model.xyz").exists()
        return
    with pytest.raises(ValueError):
        build_model_xyz(atoms, tmp_path / "model.xyz")
    assert not (tmp_path / "model.xyz").exists()


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_confsearch_accepts_only_whole_atom_freezes(tmp_path, case):
    spec, pbc_kind, freeze = case
    path, _ = write_case(tmp_path, spec, pbc_kind, freeze)
    frames = load_frames(path, what="start")
    assert len(frames) == 1
    if freeze in ("none", "whole"):
        expected = () if freeze == "none" else (0, 1, 2, 3)
        assert _fixed_indices(frames[0]) == expected
    else:
        with pytest.raises(ConfsearchPreparationError, match="FixAtoms"):
            _fixed_indices(frames[0])


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_discovery_and_task_folder_keep_the_file(tmp_path, case):
    spec, pbc_kind, freeze = case
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    path, _ = write_case(source_dir, spec, pbc_kind, freeze)
    assert discover_structures(source_dir) == [path]

    model = tmp_path / "model.model"
    model.write_bytes(b"stub")
    folder = create_task_folder(
        tmp_path / "task",
        calc_type="sp",
        structure=path,
        model_type="mace",
        model_path=model,
        task="bulk" if pbc_kind == "crystal_3d" else "molecule",
    )
    assert folder.structure.read_bytes() == path.read_bytes()
    assert _task_folder_structure(folder.path) == folder.structure
    copied, original = read_structure(folder.structure), read_structure(path)
    np.testing.assert_array_equal(copied.pbc, original.pbc)
    np.testing.assert_allclose(copied.positions, original.positions)
    for got, want in zip(
        constraint_effect(copied), constraint_effect(original), strict=True
    ):
        np.testing.assert_allclose(got, want)


@pytest.mark.parametrize("task", [*PERIODIC_TASKS, *MOLECULAR_TASKS])
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_neb_endpoint_gate(tmp_path, case, task):
    spec, pbc_kind, freeze = case
    path, _ = write_case(tmp_path, spec, pbc_kind, freeze)
    atoms = read_structure(path)
    resolved = SimpleNamespace(run_options={}, task=task)
    if gate_allows(pbc_kind, task) and atoms.cell.rank == 3:
        prepared = _prepare_endpoint(atoms, resolved, label="initial")
        np.testing.assert_array_equal(prepared.pbc, atoms.pbc)
        assert len(prepared.constraints) == len(atoms.constraints)
    else:
        with pytest.raises(NEBPreparationError):
            _prepare_endpoint(atoms, resolved, label="initial")


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_neb_accepts_only_whole_atom_freezes(tmp_path, case):
    from mliport.neb.prepare import _fixed_indices as neb_fixed_indices

    spec, pbc_kind, freeze = case
    path, _ = write_case(tmp_path, spec, pbc_kind, freeze)
    atoms = read_structure(path)
    if freeze in ("none", "whole"):
        expected = [] if freeze == "none" else [0, 1, 2, 3]
        assert neb_fixed_indices(atoms).tolist() == expected
    else:
        with pytest.raises(NEBPreparationError, match="FixAtoms"):
            neb_fixed_indices(atoms)


@pytest.mark.parametrize("task", [*PERIODIC_TASKS, *MOLECULAR_TASKS])
@pytest.mark.parametrize("pbc", ["none", "xyz"])
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_explicit_pbc_preparation_opens_the_matching_task(tmp_path, case, pbc, task):
    """`mliport structure --pbc` is the only way to change a file's periodicity.

    The prepared TRAJ must pass exactly the gate its declared PBC implies, keep
    every freeze, and never leave the original file touched.
    """
    from mliport.runners.singlepoint import SinglePointRunner
    from mliport.structure_io import prepare_structure

    spec, pbc_kind, freeze = case
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    path, _ = write_case(source_dir, spec, pbc_kind, freeze)
    original_bytes = path.read_bytes()
    original = read_structure(path)
    if pbc == "xyz" and original.cell.rank != 3:
        pytest.skip("periodic output needs three cell vectors")

    prepared_path = tmp_path / "prepared.traj"
    prepare_structure(path, prepared_path, pbc=pbc)
    assert path.read_bytes() == original_bytes
    prepared = read_structure(prepared_path)
    assert prepared.pbc.tolist() == [pbc == "xyz"] * 3
    assert len(prepared.constraints) == len(original.constraints)

    runner = SinglePointRunner(
        _Wrapper(task), output_dir=tmp_path / "out", verbose=False
    )
    expect_periodic = pbc == "xyz"
    if expect_periodic != (task in PERIODIC_TASKS):
        with pytest.raises(ValueError, match="requires"):
            runner._prepare_atoms(prepared)
        return
    ready = runner._prepare_atoms(prepared)
    moved_in, forces_in = constraint_effect(original)
    moved_out, forces_out = constraint_effect(ready)
    np.testing.assert_allclose(
        moved_out - ready.positions, moved_in - original.positions, atol=1e-9
    )
    np.testing.assert_allclose(forces_out, forces_in, atol=1e-9)

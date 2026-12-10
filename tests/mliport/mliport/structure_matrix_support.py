"""Support for the exhaustive structure-input matrix tests.

One reference system is written to every supported file format in every
periodicity / freeze combination that the format can express, then read back.
Constraint equality is judged by what the constraints *do* to a displacement
and a force (representation independent), never by their ASE class names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from ase.build import fcc111
from ase.constraints import FixAtoms, FixCartesian, FixScaled
from ase.io import write

if TYPE_CHECKING:
    from pathlib import Path

    from ase import Atoms

#: Periodicity of the reference system.  ``isolated`` has no cell at all,
#: ``isolated_boxed`` has a cell but is not periodic.
PBC_KINDS = ("crystal_3d", "slab_2d", "isolated_boxed", "isolated")

#: Freeze patterns.  ``partial`` freezes two components of four atoms and
#: ``mixed`` freezes two atoms completely plus two atoms partially.
FREEZE_KINDS = ("none", "whole", "partial", "mixed")

CARTESIAN = "cartesian"
FRACTIONAL = "fractional"

_PBC = {
    "crystal_3d": (True, True, True),
    "slab_2d": (True, True, False),
    "isolated_boxed": (False, False, False),
    "isolated": (False, False, False),
}

_T = (True, True, True)
_XY = (True, True, False)


def build_system(pbc_kind: str) -> Atoms:
    """Twelve Cu atoms in a tilted-cell slab (fractional != Cartesian masks)."""
    atoms = fcc111("Cu", size=(2, 2, 3), a=3.61, vacuum=6.0)
    cell = np.array(atoms.cell)
    cell[2] = [1.0, 0.5, cell[2][2]]
    atoms.set_cell(cell, scale_atoms=False)
    atoms.rattle(0.03, seed=7)
    atoms.pbc = _PBC[pbc_kind]
    if pbc_kind == "isolated":
        atoms.set_cell([0.0, 0.0, 0.0])
    return atoms


def frozen_masks(kind: str) -> dict[int, tuple[bool, bool, bool]]:
    """Per-atom frozen components (True = frozen)."""
    if kind == "none":
        return {}
    if kind == "whole":
        return {i: _T for i in range(4)}
    if kind == "partial":
        return {i: _XY for i in range(4)}
    if kind == "mixed":
        return {0: _T, 1: _T, 2: _XY, 3: _XY}
    raise ValueError(kind)


def truth_system(pbc_kind: str, freeze: str, semantics: str) -> Atoms:
    """Reference atoms carrying the constraints a file is meant to encode."""
    atoms = build_system(pbc_kind)
    constraints = []
    masks = frozen_masks(freeze)
    whole = [i for i, mask in masks.items() if all(mask)]
    if whole:
        constraints.append(FixAtoms(indices=whole))
    partial_class = FixCartesian if semantics == CARTESIAN else FixScaled
    constraints.extend(
        partial_class(i, mask=mask) for i, mask in masks.items() if not all(mask)
    )
    atoms.set_constraint(constraints)
    return atoms


def constraint_effect(atoms: Atoms, seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """What the attached constraints do to a fixed random move and force."""
    rng = np.random.default_rng(seed)
    moved = atoms.positions + rng.normal(0.0, 0.3, atoms.positions.shape)
    forces = rng.normal(0.0, 1.0, atoms.positions.shape)
    for constraint in atoms.constraints:
        constraint.adjust_positions(atoms, moved)
        constraint.adjust_forces(atoms, forces)
    return moved, forces


# ---------------------------------------------------------------------------
# Writers (one per format family)
# ---------------------------------------------------------------------------


def _ase_writer(fmt: str):
    def writer(path: Path, truth: Atoms, freeze: str) -> None:  # noqa: ARG001
        write(path, truth, format=fmt)

    return writer


def _xyz_row(atom) -> str:
    x, y, z = atom.position
    return f"{atom.symbol:<2s} {x:.12f} {y:.12f} {z:.12f}"


def write_gjf(path: Path, truth: Atoms, freeze: str) -> None:
    masks = frozen_masks(freeze)
    lines = ["#p opt", "", "matrix test", "", "0 1"]
    for atom in truth:
        flag = -1 if atom.index in masks else 0
        x, y, z = atom.position
        lines.append(f"{atom.symbol:<2s} {flag:>2d} {x:.12f} {y:.12f} {z:.12f}")
    for vector, periodic in zip(truth.cell, truth.pbc, strict=False):
        if periodic:
            lines.append("Tv " + " ".join(f"{v:.12f}" for v in vector))
    path.write_text("\n".join(lines) + "\n\n")


def write_orca(path: Path, truth: Atoms, freeze: str) -> None:
    masks = frozen_masks(freeze)
    lines = ["! PBE Opt"]
    if masks:
        lines += ["%geom", "  Constraints"]
        for index, mask in masks.items():
            if all(mask):
                lines.append(f"    {{ C {index} C }}")
            else:
                lines += [
                    f"    {{ {axis} {index} C }}"
                    for axis, frozen in zip("XYZ", mask, strict=False)
                    if frozen
                ]
        lines += ["  end", "end"]
    lines.append("* xyz 0 1")
    lines += [_xyz_row(atom) for atom in truth]
    lines.append("*")
    path.write_text("\n".join(lines) + "\n")


def write_cp2k(path: Path, truth: Atoms, freeze: str) -> None:
    masks = frozen_masks(freeze)
    periodic = "".join(a for a, p in zip("XYZ", truth.pbc, strict=False) if p) or "NONE"
    lines = ["&FORCE_EVAL", "  &SUBSYS", "    &CELL"]
    for name, vector in zip("ABC", truth.cell, strict=False):
        lines.append(
            f"      {name} [angstrom] " + " ".join(f"{v:.12f}" for v in vector)
        )
    lines += [f"      PERIODIC {periodic}", "    &END CELL", "    &COORD"]
    lines += [f"      {_xyz_row(atom)}" for atom in truth]
    lines += ["    &END COORD", "  &END SUBSYS", "&END FORCE_EVAL"]
    if masks:
        lines += ["&MOTION", "  &CONSTRAINT"]
        groups: dict[tuple[bool, ...], list[int]] = {}
        for index, mask in masks.items():
            groups.setdefault(mask, []).append(index + 1)
        for mask, indices in groups.items():
            components = "".join(a for a, f in zip("XYZ", mask, strict=False) if f)
            lines += [
                "    &FIXED_ATOMS",
                f"      COMPONENTS_TO_FIX {components}",
                "      LIST " + " ".join(str(i) for i in indices),
                "    &END FIXED_ATOMS",
            ]
        lines += ["  &END CONSTRAINT", "&END MOTION"]
    path.write_text("\n".join(lines) + "\n")


@dataclass(frozen=True)
class FormatSpec:
    """A file format with the system/freeze combinations it can express."""

    name: str
    filename: str
    pbc_kinds: tuple[str, ...]
    freeze_kinds: tuple[str, ...]
    semantics: str
    writer: object
    #: ``cellpar``-based formats rebuild the cell, so compare orientation-free.
    orientation_free: bool = False


ALL_FREEZE = FREEZE_KINDS
FORMATS: tuple[FormatSpec, ...] = (
    FormatSpec(
        "poscar", "POSCAR", ("crystal_3d",), ALL_FREEZE, FRACTIONAL, _ase_writer("vasp")
    ),
    FormatSpec(
        "contcar",
        "CONTCAR",
        ("crystal_3d",),
        ALL_FREEZE,
        FRACTIONAL,
        _ase_writer("vasp"),
    ),
    FormatSpec(
        "vasp_suffix",
        "slab.vasp",
        ("crystal_3d",),
        ALL_FREEZE,
        FRACTIONAL,
        _ase_writer("vasp"),
    ),
    FormatSpec(
        "cif",
        "structure.cif",
        ("crystal_3d",),
        ("none",),
        CARTESIAN,
        _ase_writer("cif"),
        True,
    ),
    FormatSpec(
        "xyz_plain",
        "structure.xyz",
        ("isolated",),
        ("none",),
        CARTESIAN,
        _ase_writer("xyz"),
    ),
    FormatSpec(
        "extxyz",
        "structure.extxyz",
        PBC_KINDS,
        ALL_FREEZE,
        CARTESIAN,
        _ase_writer("extxyz"),
    ),
    FormatSpec(
        "traj_cartesian",
        "structure.traj",
        PBC_KINDS,
        ALL_FREEZE,
        CARTESIAN,
        _ase_writer("traj"),
    ),
    FormatSpec(
        "traj_fractional",
        "structure.traj",
        PBC_KINDS,
        ALL_FREEZE,
        FRACTIONAL,
        _ase_writer("traj"),
    ),
    FormatSpec(
        "pdb",
        "structure.pdb",
        ("crystal_3d", "isolated"),
        ("none",),
        CARTESIAN,
        _ase_writer("proteindatabank"),
        True,
    ),
    FormatSpec(
        "gaussian",
        "structure.gjf",
        ("crystal_3d", "slab_2d", "isolated"),
        ("none", "whole"),
        CARTESIAN,
        write_gjf,
    ),
    FormatSpec(
        "cp2k_inp",
        "structure.inp",
        ("crystal_3d", "slab_2d", "isolated_boxed"),
        ALL_FREEZE,
        FRACTIONAL,
        write_cp2k,
    ),
    FormatSpec(
        "cp2k_restart",
        "structure.restart",
        ("crystal_3d", "slab_2d", "isolated_boxed"),
        ALL_FREEZE,
        FRACTIONAL,
        write_cp2k,
    ),
    FormatSpec(
        "orca_inp", "structure.inp", ("isolated",), ALL_FREEZE, CARTESIAN, write_orca
    ),
)


def format_cases() -> list[tuple[FormatSpec, str, str]]:
    """Every (format, periodicity, freeze) combination the format can express."""
    return [
        (spec, pbc_kind, freeze)
        for spec in FORMATS
        for pbc_kind in spec.pbc_kinds
        for freeze in spec.freeze_kinds
    ]


def case_id(case) -> str:
    spec, pbc_kind, freeze = case
    return f"{spec.name}-{pbc_kind}-{freeze}"


def write_case(directory: Path, spec: FormatSpec, pbc_kind: str, freeze: str):
    """Write one case; returns ``(file_path, truth_atoms)``."""
    truth = truth_system(pbc_kind, freeze, spec.semantics)
    path = directory / spec.filename
    spec.writer(path, truth, freeze)
    return path, truth

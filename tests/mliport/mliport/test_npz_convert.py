"""Tests for delta-encoded LAMMPS ``.npz`` -> ``.lammpstrj`` conversion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from ase.io import read

from mliport.cli import main
from mliport.writers.lammpstrj import convert_npz_to_lammpstrj

if TYPE_CHECKING:
    from pathlib import Path

#: Box lower edge is not zero, as after NPT.
_LO = 0.5


def _expected() -> np.ndarray:
    """Three frames, four atoms, integers in 0.001 Å."""
    x0 = np.array(
        [[1500, 1500, 1500], [8000, 1500, 1500], [1500, 8000, 1500], [1500] * 3]
    )
    x0[3, 2] = 8000
    # Atom 1 moves +30 Å per frame: the sum leaves the int16 range.
    step = np.zeros_like(x0)
    step[0, 0] = 30000
    step[1, 1] = -2001
    return np.stack([x0, x0 + step, x0 + 2 * step])


def _write_npz(path: Path) -> Path:
    positions = _expected()
    box = np.array([[[_LO, length]] * 3 for length in (10.5, 10.25, 10.125)])
    np.savez(
        path,
        step=np.array([0, 100, 200]),
        box=box,
        x0=positions[0].astype(np.int32),
        delta=np.diff(positions, axis=0).astype(np.int16),
    )
    return path


def _write_data(path: Path, *, order=(0, 1, 2, 3), masses: bool = True) -> Path:
    positions = _expected()[0] / 1000
    types = (1, 2, 2, 3)
    lines = ["test", "", "4 atoms", "3 atom types", ""]
    lines += [f"{_LO} 10.5 {axis}lo {axis}hi" for axis in "xyz"]
    if masses:
        lines += ["", "Masses", "", "1 6.94", "2 32.06", "3 35.45"]
    lines += ["", "Atoms # atomic", ""]
    # IDs are listed backwards: the converter has to sort by ID.
    for i in reversed(range(4)):
        x, y, z = positions[order[i]]
        lines.append(f"{i + 1} {types[i]} {x} {y} {z}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _frames(path: Path):
    return read(path, index=":", format="lammps-dump-text")


def test_positions_box_and_step_are_restored(tmp_path: Path) -> None:
    result = convert_npz_to_lammpstrj(_write_npz(tmp_path / "npt.all.npz"))

    assert result.path == tmp_path / "npt.all.lammpstrj"
    assert (result.frames, result.atoms) == (3, 4)
    frames = _frames(result.path)
    for atoms, expected, length in zip(
        frames, _expected(), (10.0, 9.75, 9.625), strict=True
    ):
        np.testing.assert_allclose(atoms.positions, expected / 1000, atol=1e-9)
        np.testing.assert_allclose(atoms.cell.lengths(), length)
    text = result.path.read_text(encoding="ascii")
    assert "ITEM: TIMESTEP\n200\n" in text
    assert "ITEM: ATOMS id type xu yu zu\n" in text


def test_data_file_supplies_elements_by_atom_id(tmp_path: Path) -> None:
    result = convert_npz_to_lammpstrj(
        _write_npz(tmp_path / "nvt.npz"),
        tmp_path / "out.lammpstrj",
        data_file=_write_data(tmp_path / "system.data"),
    )

    assert result.composition == "Li1 S2 Cl1"
    assert result.warning is None
    assert _frames(result.path)[-1].get_chemical_symbols() == ["Li", "S", "S", "Cl"]


def test_data_file_in_another_order_warns(tmp_path: Path) -> None:
    result = convert_npz_to_lammpstrj(
        _write_npz(tmp_path / "nvt.npz"),
        data_file=_write_data(tmp_path / "system.data", order=(1, 2, 3, 0)),
    )

    assert result.warning is not None
    assert "atom order" in result.warning


def test_data_file_without_masses_is_refused(tmp_path: Path) -> None:
    data = _write_data(tmp_path / "system.data", masses=False)

    with pytest.raises(ValueError, match="Masses"):
        convert_npz_to_lammpstrj(_write_npz(tmp_path / "nvt.npz"), data_file=data)


def test_other_npz_is_refused(tmp_path: Path) -> None:
    other = tmp_path / "density.npz"
    np.savez(other, cell_A=np.eye(3))

    with pytest.raises(ValueError, match="missing"):
        convert_npz_to_lammpstrj(other)
    assert not (tmp_path / "density.lammpstrj").exists()


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = _write_npz(tmp_path / "nvt.npz")
    target = tmp_path / "traj.lammpstrj"

    assert main(["convert-npz", str(source), "-o", str(target)]) == 0
    assert target.is_file()
    assert "3 frames, 4 atoms" in capsys.readouterr().out
    assert main(["convert-npz", str(tmp_path / "absent.npz")]) == 1

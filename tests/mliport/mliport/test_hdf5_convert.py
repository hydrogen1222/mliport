"""Tests for HDF5 -> ``.lammpstrj`` conversion.

The H5MD fixture has the layout that LAMMPS 22 Jul 2025 writes with
``dump h5md ... position image species``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import h5py
import numpy as np
import pytest
from ase.io import read

from mliport.cli import main
from mliport.writers.lammpstrj import convert_hdf5_to_lammpstrj

if TYPE_CHECKING:
    from pathlib import Path

STEPS = np.array([0, 50, 100])
LENGTHS = np.array([[10.0, 11.0, 12.0], [10.1, 11.1, 12.1], [10.2, 11.2, 12.2]])
TYPES = np.array([1, 2, 1])
WRAPPED = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
IMAGES = np.array([[[0, 0, 0]] * 3, [[1, 0, 0]] * 3, [[1, -2, 0]] * 3])


def _h5md(path: Path, *, keep=(0, 1, 2), groups=("all",), edges=LENGTHS, drop=()):
    keep = list(keep)
    with h5py.File(path, "w") as data:
        for name in groups:
            group = data.create_group(f"particles/{name}")
            box = group.create_group("box")
            box.attrs["boundary"] = [b"periodic"] * 3
            saved = box.create_group("edges")
            saved["step"] = STEPS
            saved["value"] = edges
            for key, value in (
                ("position", np.repeat(WRAPPED[None, keep], 3, axis=0)),
                ("image", IMAGES[:, keep]),
                ("species", np.repeat(TYPES[None, keep], 3, axis=0)),
            ):
                if key not in drop:
                    element = group.create_group(key)
                    element["value"] = value
                    element["step"] = saved["step"]
    return path


def _data_file(path: Path, types=TYPES) -> Path:
    atoms = "\n".join(
        f"{i} {kind} {x} {y} {z}"
        for i, (kind, (x, y, z)) in enumerate(zip(types, WRAPPED, strict=True), 1)
    )
    path.write_text(
        "test\n\n3 atoms\n2 atom types\n\n0 10 xlo xhi\n0 11 ylo yhi\n0 12 zlo zhi\n"
        f"\nMasses\n\n1 6.94\n2 32.06\n\nAtoms # atomic\n\n{atoms}\n",
        encoding="utf-8",
    )
    return path


def _frames(path: Path):
    return read(path, index=":", format="lammps-dump-text")


def test_images_unwrap_the_positions_with_the_box_of_their_frame(tmp_path):
    result = convert_hdf5_to_lammpstrj(_h5md(tmp_path / "nvt.h5"))

    assert result.path == tmp_path / "nvt.lammpstrj"
    assert (result.frames, result.atoms, result.typed) == (3, 3, True)
    for atoms, length, image in zip(_frames(result.path), LENGTHS, IMAGES, strict=True):
        np.testing.assert_allclose(atoms.positions, WRAPPED + image * length)
        np.testing.assert_allclose(atoms.cell.lengths(), length)
    text = result.path.read_text(encoding="ascii")
    assert "ITEM: TIMESTEP\n100\n" in text
    assert "ITEM: ATOMS id type xu yu zu\n1 1 " in text


def test_positions_without_images_are_not_called_unwrapped(tmp_path):
    source = _h5md(tmp_path / "nvt.h5", drop=("image", "species"))
    result = convert_hdf5_to_lammpstrj(source)
    assert "ITEM: ATOMS id type x y z\n" in result.path.read_text(encoding="ascii")
    assert not result.typed


def test_data_file_names_the_elements_of_a_part_of_the_system(tmp_path):
    """A Li-only dump has fewer atoms than the data file; its types still fit."""
    result = convert_hdf5_to_lammpstrj(
        _h5md(tmp_path / "li.h5", keep=(0, 2)),
        data_file=_data_file(tmp_path / "system.data"),
    )
    assert result.composition == "Li2"
    assert _frames(result.path)[-1].get_chemical_symbols() == ["Li", "Li"]


def test_data_file_with_other_types_is_refused(tmp_path):
    with pytest.raises(ValueError, match="another atom order"):
        convert_hdf5_to_lammpstrj(
            _h5md(tmp_path / "nvt.h5"),
            data_file=_data_file(tmp_path / "system.data", types=(2, 1, 1)),
        )
    assert not (tmp_path / "nvt.lammpstrj").exists()


def test_tilted_cell(tmp_path):
    cell = np.array([[10.0, 0, 0], [-3.0, 9.0, 0], [1.5, -2.0, 8.0]])
    source = _h5md(tmp_path / "nvt.h5", edges=np.repeat(cell[None], 3, axis=0))
    atoms = _frames(convert_hdf5_to_lammpstrj(source).path)[1]
    np.testing.assert_allclose(atoms.cell.array, cell)
    np.testing.assert_allclose(atoms.positions, WRAPPED + cell[0])


def test_cell_that_is_not_in_lammps_orientation_is_refused(tmp_path):
    cell = np.array([[10.0, 1.0, 0], [0, 9.0, 0], [0, 0, 8.0]])
    source = _h5md(tmp_path / "nvt.h5", edges=np.repeat(cell[None], 3, axis=0))
    with pytest.raises(ValueError, match="a along x"):
        convert_hdf5_to_lammpstrj(source)
    assert list(tmp_path.iterdir()) == [source]


def test_constant_box_fixed_interval_and_length_unit(tmp_path):
    source = _h5md(tmp_path / "nvt.h5", drop=("image",))
    with h5py.File(source, "a") as data:
        group = data["particles/all"]
        del group["box/edges"], group["position/step"]
        group["box/edges"] = LENGTHS[0] / 10
        group["box/edges"].attrs["unit"] = "nm"
        group["position/step"] = 20
        group["position/step"].attrs["offset"] = 1000
    result = convert_hdf5_to_lammpstrj(source)
    frames = _frames(result.path)
    np.testing.assert_allclose(frames[2].cell.lengths(), LENGTHS[0])
    assert "ITEM: TIMESTEP\n1040\n" in result.path.read_text(encoding="ascii")


def test_unknown_length_unit_is_refused(tmp_path):
    source = _h5md(tmp_path / "nvt.h5")
    with h5py.File(source, "a") as data:
        data["particles/all/position/value"].attrs["unit"] = "bohr"
    with pytest.raises(ValueError, match="bohr"):
        convert_hdf5_to_lammpstrj(source)


def test_several_groups_need_a_choice(tmp_path):
    source = _h5md(tmp_path / "nvt.h5", groups=("all", "li"))
    with pytest.raises(ValueError, match="--group: all, li"):
        convert_hdf5_to_lammpstrj(source)
    assert convert_hdf5_to_lammpstrj(source, group="li").frames == 3


@pytest.mark.parametrize("parent", ["", "trajectory/"])
def test_delta_layout_in_hdf5_equals_the_npz(tmp_path, parent):
    position = np.cumsum(np.full((3, 2, 3), 30000), axis=0)
    arrays = {
        "step": STEPS,
        "box": np.array([[[0.5, 10.5]] * 3] * 3),
        "x0": position[0].astype(np.int32),
        "delta": np.diff(position, axis=0).astype(np.int16),
    }
    np.savez(tmp_path / "a.npz", **arrays)
    with h5py.File(tmp_path / "b.h5", "w") as data:
        for key, value in arrays.items():
            data[parent + key] = value
    assert main(["convert-npz", str(tmp_path / "a.npz")]) == 0
    assert main(["convert-hdf5", str(tmp_path / "b.h5")]) == 0
    assert (tmp_path / "a.lammpstrj").read_bytes() == (
        tmp_path / "b.lammpstrj"
    ).read_bytes()


def test_other_hdf5_is_refused_with_its_contents(tmp_path, capsys):
    source = tmp_path / "other.h5"
    with h5py.File(source, "w") as data:
        data["md/coords"] = np.zeros((5, 3, 3))
    assert main(["convert-hdf5", str(source)]) == 1
    assert "md/coords (5, 3, 3)" in capsys.readouterr().out
    assert not (tmp_path / "other.lammpstrj").exists()

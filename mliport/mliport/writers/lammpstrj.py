"""Convert ``.npz`` and HDF5 trajectories of LAMMPS runs to ``.lammpstrj``.

``.lammpstrj`` is the LAMMPS text dump. OVITO and VMD both read it, including
the box of every frame, so an NPT run keeps its changing cell.

Two layouts are read. The delta-encoded one, in ``.npz`` or HDF5::

    step   (T,)         MD step of each frame
    box    (T, 3, 2)    orthogonal box bounds [lo, hi] of each frame, in Å
    x0     (N, 3)       first frame, integers in units of 0.001 Å
    delta  (T-1, N, 3)  change from the previous frame, same unit

so ``position[t] = (x0 + sum(delta[:t])) / 1000``. Positions are written as
stored, unwrapped (``xu yu zu``). It records neither boundary flags (the box is
written as periodic) nor atom types.

The other one is H5MD (``dump h5md`` in LAMMPS, https://www.nongnu.org/h5md/)::

    particles/<group>/position/{step, value (T, N, 3)}
    particles/<group>/box/edges         (T, 3), (T, 3, 3) or constant
    particles/<group>/image/value       optional, (T, N, 3)
    particles/<group>/species           optional, LAMMPS atom types

With ``image`` the positions are unwrapped; without it they are written as
stored (``x y z``). H5MD stores the lengths of the box but not its lower corner,
which is written as 0.

Elements can be taken from the LAMMPS data file of the same system.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ase.io import read

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    import h5py
    from ase import Atoms

_KEYS = ("step", "box", "x0", "delta")
_UNITS_PER_ANGSTROM = 1000
#: Length units H5MD files name; LAMMPS writes none (metal and real use Å).
_ANGSTROM_PER_UNIT = {"": 1.0, "angstrom": 1.0, "å": 1.0, "nm": 10.0}
#: Median distance between the data file and frame 0 above which the two are
#: unlikely to list the atoms in the same order.
_ORDER_TOLERANCE_A = 2.0


@dataclass(frozen=True)
class Conversion:
    """What a converter wrote."""

    path: Path
    frames: int
    atoms: int
    composition: str | None = None
    warning: str | None = None
    #: Whether the trajectory itself holds atom types.
    typed: bool = False


@dataclass(frozen=True)
class _Frame:
    """One frame, in Å."""

    step: int
    #: Cell vectors as rows and the lower corner of the box.
    cell: np.ndarray
    origin: np.ndarray
    positions: np.ndarray


def _load_delta(
    data: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    step, box, x0, delta = (np.asarray(data[key]) for key in _KEYS)

    frames = step.shape[0] if step.ndim == 1 else 0
    atoms = x0.shape[0] if x0.ndim == 2 else 0
    if (
        frames == 0
        or atoms == 0
        or box.shape != (frames, 3, 2)
        or x0.shape != (atoms, 3)
        or delta.shape != (frames - 1, atoms, 3)
    ):
        raise ValueError(
            "inconsistent shapes: expected step (T,), box (T, 3, 2), x0 (N, 3), "
            f"delta (T-1, N, 3); got {step.shape}, {box.shape}, {x0.shape}, "
            f"{delta.shape}"
        )
    if x0.dtype.kind not in "iu" or delta.dtype.kind not in "iu":
        raise ValueError("x0 and delta must be integers (units of 0.001 Å)")
    if not np.all(box[:, :, 1] > box[:, :, 0]):
        raise ValueError("box bounds must satisfy hi > lo in every frame")
    return step, box, x0, delta


def _delta_frames(
    step: np.ndarray, box: np.ndarray, x0: np.ndarray, delta: np.ndarray
) -> Iterable[_Frame]:
    # int64: the running sum leaves the range of the stored int16 differences.
    position = x0.astype(np.int64)
    for frame, md_step in enumerate(step):
        if frame:
            position += delta[frame - 1]
        low, high = box[frame].T
        yield _Frame(
            int(md_step), np.diag(high - low), low, position / _UNITS_PER_ANGSTROM
        )


def _read_data_file(path: Path) -> Atoms:
    # Without masses ASE would take type 1, 2, 3 to mean H, He, Li.
    text = path.read_text(encoding="utf-8", errors="replace")
    if not re.search(r"^\s*Masses\b", text, re.MULTILINE):
        raise ValueError(
            f"{path} has no Masses section, so its atom types cannot be mapped "
            "to elements"
        )
    return read(path, format="lammps-data")


def _order_mismatch_A(atoms: Atoms, first: _Frame) -> float:
    """Median distance between the data file and frame 0, atom by atom.

    Compared in fractional coordinates, so a different box size does not count,
    and after removing the common shift of all atoms.
    """
    data_scaled = np.linalg.solve(
        atoms.cell.array.T, (atoms.positions - atoms.get_celldisp().ravel()).T
    ).T
    diff = (
        np.linalg.solve(first.cell.T, (first.positions - first.origin).T).T
        - data_scaled
    )
    diff -= np.round(diff)
    diff -= np.median(diff, axis=0)
    diff -= np.round(diff)
    return float(np.median(np.linalg.norm(diff @ first.cell, axis=1)))


def _box_lines(frame: _Frame, flags: str) -> str:
    """``BOX BOUNDS`` of one frame, with tilt factors if the cell has any."""
    (lx, ab, ac), (xy, ly, bc), (xz, yz, lz) = frame.cell.tolist()
    if max(abs(ab), abs(ac), abs(bc)) > 1e-6 * lx or min(lx, ly, lz) <= 0:
        raise ValueError(
            "the cell must have a along x and b in the xy plane, as in LAMMPS; "
            f"step {frame.step} has {frame.cell.tolist()}"
        )
    low = frame.origin
    high = np.add(low, (lx, ly, lz))
    if not (xy or xz or yz):
        rows = [f"{lo:.16g} {hi:.16g}\n" for lo, hi in zip(low, high, strict=True)]
        return f"ITEM: BOX BOUNDS {flags}\n" + "".join(rows)
    # LAMMPS writes the bounding box of a tilted cell.
    low = np.add(low, (min(0, xy, xz, xy + xz), min(0, yz), 0))
    high = np.add(high, (max(0, xy, xz, xy + xz), max(0, yz), 0))
    rows = [
        f"{lo:.16g} {hi:.16g} {tilt:.16g}\n"
        for lo, hi, tilt in zip(low, high, (xy, xz, yz), strict=True)
    ]
    return f"ITEM: BOX BOUNDS xy xz yz {flags}\n" + "".join(rows)


def _write(
    target: Path,
    frames: Iterable[_Frame],
    *,
    natoms: int,
    decimals: int,
    data_file: str | Path | None,
    types: np.ndarray | None = None,
    unwrapped: bool = True,
    flags: str = "pp pp pp",
) -> Conversion:
    """Write ``frames`` to ``target``; the file appears only when complete."""
    frames = iter(frames)
    first = next(frames)
    composition = warning = None
    labels = [str(kind) for kind in ([1] * natoms if types is None else types)]
    columns = "id type"

    if data_file is not None:
        atoms = _read_data_file(Path(data_file))
        data_types = atoms.arrays["type"]
        if np.any(data_types < 1):  # "Atom Type Labels" files give names
            data_types = np.unique(atoms.numbers, return_inverse=True)[1] + 1
        symbols = atoms.get_chemical_symbols()
        if len(atoms) == natoms:
            if types is not None and np.any(data_types != types):
                raise ValueError(
                    f"the atom types in {data_file} differ from those in the "
                    "trajectory: another system or another atom order"
                )
            distance = _order_mismatch_A(atoms, first)
            if distance > _ORDER_TOLERANCE_A:
                warning = (
                    f"atoms in {data_file} are {distance:.1f} Å (median) from the "
                    "first frame; the atom order may differ, so check the elements"
                )
        elif types is None:
            raise ValueError(
                f"{data_file} has {len(atoms)} atoms but the trajectory has {natoms}"
            )
        else:  # part of the system, such as Li only: the type names the element
            element_of = dict(zip(data_types.tolist(), symbols, strict=True))
            unknown = sorted(set(types.tolist()) - set(element_of))
            if unknown:
                raise ValueError(f"{data_file} has no atoms of type {unknown}")
            data_types = types
            symbols = [element_of[kind] for kind in types.tolist()]
        columns = "id type element"
        labels = [
            f"{kind} {symbol}" for kind, symbol in zip(data_types, symbols, strict=True)
        ]
        composition = " ".join(f"{el}{n}" for el, n in Counter(symbols).items())

    # One template per frame: only the coordinates change.
    number = f"%.{decimals}f"
    rows = "".join(
        f"{index} {label} {number} {number} {number}\n"
        for index, label in enumerate(labels, start=1)
    )
    columns += " xu yu zu" if unwrapped else " x y z"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    count = 0
    try:
        with partial.open("w", encoding="ascii", newline="\n") as out:
            for frame in chain([first], frames):
                out.write(
                    f"ITEM: TIMESTEP\n{frame.step}\n"
                    f"ITEM: NUMBER OF ATOMS\n{natoms}\n"
                    f"{_box_lines(frame, flags)}"
                    f"ITEM: ATOMS {columns}\n"
                )
                out.write(rows % tuple(frame.positions.ravel().tolist()))
                count += 1
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return Conversion(
        target, count, natoms, composition, warning, typed=types is not None
    )


def _paths(input_path: str | Path, output_path: str | Path | None) -> tuple[Path, Path]:
    source = Path(input_path)
    target = Path(output_path) if output_path else source.with_suffix(".lammpstrj")
    if target.resolve() == source.resolve():
        raise ValueError("output file must differ from the input file")
    return source, target


def convert_npz_to_lammpstrj(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    data_file: str | Path | None = None,
) -> Conversion:
    """Write the trajectory in ``input_path`` as a ``.lammpstrj`` file.

    Args:
        input_path: ``.npz`` with ``step``, ``box``, ``x0`` and ``delta``.
        output_path: Destination. Defaults to the input name with the suffix
            replaced by ``.lammpstrj``.
        data_file: LAMMPS data file with a ``Masses`` section. Its atoms are
            matched to the trajectory in order of atom ID. Without it every
            atom gets type 1 and no element.
    """
    source, target = _paths(input_path, output_path)
    with np.load(source, allow_pickle=False) as data:
        missing = [key for key in _KEYS if key not in data.files]
        if missing:
            raise ValueError(
                f"{source} is not a delta-encoded trajectory: missing {missing}, "
                f"found {data.files}"
            )
        arrays = _load_delta(data)
    return _write(
        target,
        _delta_frames(*arrays),
        natoms=len(arrays[2]),
        decimals=3,
        data_file=data_file,
    )


# ---------------------------------------------------------------------------
# HDF5
# ---------------------------------------------------------------------------


def convert_hdf5_to_lammpstrj(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    data_file: str | Path | None = None,
    group: str | None = None,
) -> Conversion:
    """Write an HDF5 trajectory as a ``.lammpstrj`` file.

    Args:
        input_path: H5MD file, or HDF5 file that holds ``step``, ``box``, ``x0``
            and ``delta`` in one group.
        output_path: Destination. Defaults to the input name with the suffix
            replaced by ``.lammpstrj``.
        data_file: LAMMPS data file with a ``Masses`` section, for the elements.
        group: Particle group to convert if an H5MD file holds several.
    """
    try:
        import h5py  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "reading HDF5 needs h5py; install it with: "
            f"uv pip install --python {sys.executable} h5py"
        ) from exc

    source, target = _paths(input_path, output_path)
    with h5py.File(source, "r") as data:
        if isinstance(data.get("particles"), h5py.Group) and len(data["particles"]):
            return _convert_h5md(data["particles"], target, data_file, group)
        names: list[str] = []
        data.visititems(
            lambda name, item: names.append(name)
            if isinstance(item, h5py.Dataset)
            else None
        )
        # The four arrays may sit in the root or in a group of their own.
        parents = {name.rpartition("/")[0] for name in names}
        holders = [
            parent
            for parent in sorted(parents)
            if all(f"{parent}/{key}".lstrip("/") in names for key in _KEYS)
        ]
        if len(holders) != 1:
            listing = ", ".join(f"{name} {data[name].shape}" for name in names[:30])
            raise ValueError(
                f"{source} has no layout that can be read: expected H5MD "
                f"(particles/<group>/position) or {list(_KEYS)} in one group. "
                f"Datasets found: {listing or 'none'}"
            )
        holder = data[holders[0]] if holders[0] else data
        arrays = _load_delta({key: holder[key][()] for key in _KEYS})
    return _write(
        target,
        _delta_frames(*arrays),
        natoms=len(arrays[2]),
        decimals=3,
        data_file=data_file,
    )


def _values(element: h5py.Group | h5py.Dataset) -> h5py.Dataset:
    """H5MD element: a dataset if constant, else a group with ``value``."""
    return element["value"] if hasattr(element, "keys") else element


def _length_scale(values: h5py.Dataset) -> float:
    unit = values.attrs.get("unit", "")
    unit = unit.decode() if isinstance(unit, bytes) else str(unit)
    if unit.strip().lower() not in _ANGSTROM_PER_UNIT:
        raise ValueError(f"unknown length unit {unit!r} in {values.name}")
    return _ANGSTROM_PER_UNIT[unit.strip().lower()]


def _steps(element: h5py.Group, frames: int) -> np.ndarray:
    """MD step of every frame; H5MD also allows a fixed interval."""
    step = element["step"]
    if step.shape == ():
        return int(step.attrs.get("offset", 0)) + np.arange(frames) * int(step[()])
    return step[()]


def _convert_h5md(
    particles: h5py.Group,
    target: Path,
    data_file: str | Path | None,
    group: str | None,
) -> Conversion:
    if group is None and len(particles) == 1:
        group = next(iter(particles))
    if group is None or group not in particles:
        raise ValueError(
            f"choose one particle group with --group: {', '.join(particles)}"
        )
    chosen = particles[group]
    if "position" not in chosen:
        raise ValueError(f"particle group {group!r} holds no positions")
    position = _values(chosen["position"])
    if position.ndim != 3 or position.shape[2] != 3 or 0 in position.shape:
        raise ValueError(f"position must have shape (T, N, 3), got {position.shape}")
    frames, natoms, _ = position.shape
    step = _steps(chosen["position"], frames)

    box = chosen.get("box")
    if box is None or "edges" not in box:
        raise ValueError(f"particle group {group!r} has no box")
    edges = _values(box["edges"])
    vectors = edges[()] * _length_scale(edges)
    if edges.name == box["edges"].name:  # one box for the whole run
        vectors = np.broadcast_to(vectors, (frames, *vectors.shape))
    elif not np.array_equal(_steps(box["edges"], len(vectors)), step):
        raise ValueError("box and positions were not saved at the same steps")
    if vectors.ndim == 2:
        vectors = vectors[:, :, None] * np.eye(3)
    boundary = [
        item.decode() if isinstance(item, bytes) else str(item)
        for item in box.attrs.get("boundary", ["periodic"] * 3)
    ]

    image = _values(chosen["image"]) if "image" in chosen else None
    if image is not None and image.shape != position.shape:
        raise ValueError(f"image has shape {image.shape}, position {position.shape}")
    types = None
    if "species" in chosen:
        species = _values(chosen["species"])
        types = species[0] if species.ndim == 2 else species[()]
        if species.ndim == 2 and not np.array_equal(types, species[-1]):
            raise ValueError("atom types change during the run")
    scale = _length_scale(position)

    def read_frames() -> Iterable[_Frame]:
        # Reading whole chunks: a chunk may hold many frames.
        block = max(1, (position.chunks or (1,))[0])
        for start in range(0, frames, block):
            part = slice(start, start + block)
            stored = position[part] * scale
            if image is not None:
                stored = stored + image[part] @ vectors[part]
            for offset, xyz in enumerate(stored):
                index = start + offset
                yield _Frame(int(step[index]), vectors[index], np.zeros(3), xyz)

    return _write(
        target,
        read_frames(),
        natoms=natoms,
        decimals=6,
        data_file=data_file,
        types=types,
        unwrapped=image is not None,
        flags=" ".join("pp" if item == "periodic" else "ff" for item in boundary),
    )

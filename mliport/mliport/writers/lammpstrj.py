"""Convert a delta-encoded LAMMPS ``.npz`` trajectory to ``.lammpstrj``.

``.lammpstrj`` is the LAMMPS text dump. OVITO and VMD both read it, including
the box of every frame, so an NPT run keeps its changing cell.

The ``.npz`` layout read here::

    step   (T,)         MD step of each frame
    box    (T, 3, 2)    orthogonal box bounds [lo, hi] of each frame, in Å
    x0     (N, 3)       first frame, integers in units of 0.001 Å
    delta  (T-1, N, 3)  change from the previous frame, same unit

so ``position[t] = (x0 + sum(delta[:t])) / 1000``. Positions are written as
stored, unwrapped (``xu yu zu``). The ``.npz`` records neither boundary flags
(the box is written as periodic) nor atom types; types and elements can be
taken from the LAMMPS data file of the same system.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ase.io import read

if TYPE_CHECKING:
    from ase import Atoms

_KEYS = ("step", "box", "x0", "delta")
_UNITS_PER_ANGSTROM = 1000
#: Median distance between the data file and frame 0 above which the two are
#: unlikely to list the atoms in the same order.
_ORDER_TOLERANCE_A = 2.0


@dataclass(frozen=True)
class NpzConversion:
    """What :func:`convert_npz_to_lammpstrj` wrote."""

    path: Path
    frames: int
    atoms: int
    composition: str | None = None
    warning: str | None = None


def _load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in _KEYS if key not in data.files]
        if missing:
            raise ValueError(
                f"{path} is not a delta-encoded trajectory: missing {missing}, "
                f"found {data.files}"
            )
        step, box, x0, delta = (data[key] for key in _KEYS)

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


def _read_data_file(path: Path, natoms: int) -> Atoms:
    # Without masses ASE would take type 1, 2, 3 to mean H, He, Li.
    text = path.read_text(encoding="utf-8", errors="replace")
    if not re.search(r"^\s*Masses\b", text, re.MULTILINE):
        raise ValueError(
            f"{path} has no Masses section, so its atom types cannot be mapped "
            "to elements"
        )
    atoms = read(path, format="lammps-data")
    if len(atoms) != natoms:
        raise ValueError(
            f"{path} has {len(atoms)} atoms but the trajectory has {natoms}"
        )
    return atoms


def _order_mismatch_A(atoms: Atoms, first: np.ndarray, box: np.ndarray) -> float:
    """Median distance between the data file and frame 0, atom by atom.

    Compared in fractional coordinates, so a different box size does not count,
    and after removing the common shift of all atoms.
    """
    length = box[:, 1] - box[:, 0]
    data_scaled = (atoms.positions - atoms.get_celldisp().ravel()) / (
        atoms.cell.lengths()
    )
    diff = (first - box[:, 0]) / length - data_scaled
    diff -= np.round(diff)
    diff -= np.median(diff, axis=0)
    diff -= np.round(diff)
    return float(np.median(np.linalg.norm(diff * length, axis=1)))


def convert_npz_to_lammpstrj(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    data_file: str | Path | None = None,
) -> NpzConversion:
    """Write the trajectory in ``input_path`` as a ``.lammpstrj`` file.

    Args:
        input_path: ``.npz`` with ``step``, ``box``, ``x0`` and ``delta``.
        output_path: Destination. Defaults to the input name with the suffix
            replaced by ``.lammpstrj``.
        data_file: LAMMPS data file with a ``Masses`` section. Its atoms are
            matched to the trajectory in order of atom ID. Without it every
            atom gets type 1 and no element.
    """
    source = Path(input_path)
    target = Path(output_path) if output_path else source.with_suffix(".lammpstrj")
    if target.resolve() == source.resolve():
        raise ValueError("output file must differ from the input file")

    step, box, x0, delta = _load(source)
    natoms = len(x0)
    composition = warning = None
    columns = "id type xu yu zu"
    labels = ["1"] * natoms

    if data_file is not None:
        atoms = _read_data_file(Path(data_file), natoms)
        symbols = atoms.get_chemical_symbols()
        types = atoms.arrays["type"]
        if np.any(types < 1):  # "Atom Type Labels" files give names, not numbers
            types = np.unique(atoms.numbers, return_inverse=True)[1] + 1
        columns = "id type element xu yu zu"
        labels = [
            f"{kind} {symbol}" for kind, symbol in zip(types, symbols, strict=True)
        ]
        composition = " ".join(f"{el}{n}" for el, n in Counter(symbols).items())
        distance = _order_mismatch_A(atoms, x0 / _UNITS_PER_ANGSTROM, box[0])
        if distance > _ORDER_TOLERANCE_A:
            warning = (
                f"atoms in {data_file} are {distance:.1f} Å (median) from the "
                "first frame; the atom order may differ, so check the elements"
            )

    # One template per frame: only the coordinates change.
    rows = "".join(
        f"{index} {label} %.3f %.3f %.3f\n"
        for index, label in enumerate(labels, start=1)
    )
    # int64: the running sum leaves the range of the stored int16 differences.
    position = x0.astype(np.int64)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="ascii", newline="\n") as out:
        for frame, md_step in enumerate(step):
            if frame:
                position += delta[frame - 1]
            out.write(
                f"ITEM: TIMESTEP\n{int(md_step)}\n"
                f"ITEM: NUMBER OF ATOMS\n{natoms}\n"
                "ITEM: BOX BOUNDS pp pp pp\n"
            )
            out.writelines(f"{lo:.16g} {hi:.16g}\n" for lo, hi in box[frame])
            out.write(f"ITEM: ATOMS {columns}\n")
            out.write(rows % tuple((position / _UNITS_PER_ANGSTROM).ravel().tolist()))

    return NpzConversion(target, len(step), natoms, composition, warning)

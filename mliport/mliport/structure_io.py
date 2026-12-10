"""Unified, conservative atomistic structure import.

Quantum chemistry input is a geometry source, not a request to execute DFT.
Unsupported coordinate/constraint syntax is rejected, never silently discarded.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from ase import Atoms, io
from ase.cell import Cell
from ase.constraints import FixAtoms, FixCartesian, FixScaled
from ase.data import atomic_numbers
from ase.units import Bohr

CUSTOM_SUFFIXES = {".gjf", ".com", ".inp", ".restart"}
STRUCTURE_SUFFIXES = (
    ".cif",
    ".mcif",
    ".xyz",
    ".extxyz",
    ".vasp",
    ".poscar",
    ".contcar",
    ".traj",
    ".pdb",
    ".gjf",
    ".com",
    ".inp",
    ".restart",
)
DEFAULT_STRUCTURE_NAMES = (
    "POSCAR",
    "CONTCAR",
    "structure.cif",
    "structure.xyz",
    "structure.traj",
    "structure.gjf",
    "structure.inp",
    "structure.restart",
    "structure.pdb",
)


def discover_structures(directory: str | Path) -> list[Path]:
    return sorted(
        p
        for p in Path(directory).iterdir()
        if p.is_file()
        and (
            p.suffix.lower() in STRUCTURE_SUFFIXES
            or p.name.upper().startswith(("POSCAR", "CONTCAR"))
        )
    )


def _number(value):
    return float(value.replace("D", "E").replace("d", "e"))


def _symbol(value):
    symbol = value.capitalize()
    if symbol not in atomic_numbers or symbol == "X":
        raise ValueError(f"Unsupported atom label {value!r}")
    return symbol


def _build(symbols, positions, *, cell=None, pbc=False, charge=None, mult=None):
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=pbc)
    if charge is not None:
        atoms.info["charge"] = int(charge)
    if mult is not None:
        if int(mult) < 1:
            raise ValueError("Spin multiplicity must be positive")
        atoms.info["spin_multiplicity"] = int(mult)
    return atoms


def _validate(atoms):
    if not len(atoms):
        raise ValueError("Empty structure")
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError("Non-finite structure")
    if atoms.pbc.any():
        vectors = np.asarray(atoms.cell)[atoms.pbc]
        if np.linalg.matrix_rank(vectors) != len(vectors):
            raise ValueError("Missing or dependent periodic cell vectors")
    return atoms


def canonical_constraints(atoms):
    """Merge equivalent frozen-coordinate constraints into one canonical form.

    ASE's own readers emit one constraint per atom (extXYZ even adds an empty
    one for every free atom), so the same freeze looks different per format and
    the MD constraint whitelist then sees a "compound" constraint.  The result
    is one ``FixAtoms`` for fully frozen atoms plus one ``FixCartesian`` /
    ``FixScaled`` per distinct frozen-component mask; the physical action of the
    constraints is unchanged.  Fully frozen ``FixScaled`` atoms stay
    ``FixScaled`` (they follow the cell), and every other constraint type is
    passed through untouched.
    """
    if not atoms.constraints:
        return atoms
    whole: set[int] = set()
    tables = {FixCartesian: {}, FixScaled: {}}
    other = []
    for constraint in atoms.constraints:
        table = tables.get(type(constraint))
        if type(constraint) is FixAtoms:
            whole.update(int(i) for i in constraint.get_indices())
        elif table is None:
            other.append(constraint)
        else:
            mask = np.asarray(constraint.mask, dtype=bool)
            for index in constraint.get_indices():
                table[int(index)] = table.get(int(index), np.zeros(3, bool)) | mask
    for index, mask in list(tables[FixCartesian].items()):
        if mask.all():
            whole.add(index)
    canonical = [FixAtoms(indices=sorted(whole))] if whole else []
    for constraint_class, table in tables.items():
        groups: dict[tuple[bool, ...], list[int]] = {}
        for index, mask in sorted(table.items()):
            if index in whole or not mask.any():
                continue
            if constraint_class is FixCartesian and mask.all():
                continue
            groups.setdefault(tuple(bool(x) for x in mask), []).append(index)
        canonical.extend(
            constraint_class(indices, mask=list(mask))
            for mask, indices in sorted(groups.items())
        )
    atoms.set_constraint(canonical + other)
    return atoms


def resolve_electronic_state(atoms, *, task, molecular, charge=None, spin=None):
    """Combine file-declared charge/multiplicity with explicit run options.

    Gaussian/ORCA/CP2K inputs declare a total charge and spin multiplicity.
    Only UMA ``omol`` consumes both (spin *is* the multiplicity there).  For
    every other task a declared non-neutral or open-shell state would be
    silently dropped by the model, so it is refused unless the user passes the
    matching explicit option, which is taken as acknowledging a model that
    reads it (generic MACE reads *unpaired electrons*, hence no conversion).
    """
    declared_charge = float(atoms.info.get("charge", 0) or 0)
    declared_multiplicity = int(atoms.info.get("spin_multiplicity", 1))
    if charge is not None:
        atoms.info["charge"] = charge
    if spin is not None:
        atoms.info["spin"] = spin
    if task == "omol":
        atoms.info.setdefault("charge", 0)
        atoms.info.setdefault("spin", declared_multiplicity)
        return atoms
    if charge is None and declared_charge != 0:
        raise ValueError(
            f"Input declares total charge {declared_charge:g}, but task {task!r} "
            "does not consume it and mliport will not drop it silently. Use UMA "
            "omol, or pass --charge explicitly for a charge-aware model."
        )
    if spin is None and declared_multiplicity != 1:
        raise ValueError(
            f"Input declares spin multiplicity {declared_multiplicity}, but task "
            f"{task!r} has no multiplicity input. Open-shell input requires an "
            "explicit model-specific --spin (generic MACE counts unpaired "
            "electrons, not multiplicity)."
        )
    if molecular:
        atoms.info.setdefault("charge", 0)
    return atoms


def _gaussian(text):
    sections = re.split(r"\n\s*\n", text.strip())
    if len(sections) != 3 or not re.search(r"(?m)^\s*#", sections[0]):
        raise ValueError(
            "Expected Gaussian route, title and explicit Cartesian geometry; extra sections unsupported"
        )
    if re.search(
        r"modredundant|addredundant|readopt|geom\s*=\s*(?:allcheck|check)|oniom|z-matrix|units\s*=\s*bohr|link1",
        text,
        re.I,
    ):
        raise ValueError("Unsupported Gaussian geometry, constraints or units")
    lines = sections[2].splitlines()
    state = lines.pop(0).split()
    if len(state) != 2:
        raise ValueError("Expected one charge/multiplicity pair")
    symbols, positions, vectors, fixed = [], [], [], []
    for line in lines:
        row = line.split()
        if not row:
            continue
        if row[0].lower() == "tv":
            if len(row) != 4:
                raise ValueError("Gaussian Tv requires three components")
            vectors.append([_number(x) for x in row[1:]])
            continue
        if len(row) == 5:
            flag = int(row[1])
            if flag not in (-1, 0):
                raise ValueError("Only Gaussian freeze flags -1 and 0 supported")
            if flag == -1:
                fixed.append(len(symbols))
        elif len(row) != 4:
            raise ValueError("Expected Gaussian Cartesian atom [freeze] x y z")
        symbols.append(_symbol(row[0]))
        positions.append([_number(x) for x in row[-3:]])
    if len(vectors) > 3:
        raise ValueError("Too many Gaussian Tv vectors")
    cell = vectors + [[0.0] * 3 for _ in range(3 - len(vectors))]
    atoms = _build(
        symbols,
        positions,
        cell=cell,
        pbc=[i < len(vectors) for i in range(3)],
        charge=state[0],
        mult=state[1],
    )
    if fixed:
        atoms.set_constraint(FixAtoms(indices=fixed))
    return atoms


def _orca(text):
    clean = "\n".join(line.split("#", 1)[0].strip() for line in text.splitlines())
    starts = list(re.finditer(r"(?im)^\s*\*\s*xyz\s+([+-]?\d+)\s+(\d+)\s*$", clean))
    if len(starts) != 1 or re.search(
        r"(?im)^\s*(?:%coords|\*\s*(?:xyzfile|int|gzmt))\b", clean
    ):
        raise ValueError("ORCA requires one inline '* xyz charge multiplicity' block")
    start = starts[0]
    tail = clean[start.end() :]
    end = re.search(r"(?m)^\s*\*\s*$", tail)
    if end is None:
        raise ValueError("Unterminated ORCA xyz block")
    symbols, positions = [], []
    for line in tail[: end.start()].splitlines():
        row = line.split()
        if not row:
            continue
        if len(row) != 4:
            raise ValueError("Only Cartesian ORCA atom rows supported")
        symbols.append(_symbol(row[0]))
        positions.append([_number(x) for x in row[1:]])
    outside = clean[: start.start()] + "\n" + tail[end.end() :]
    if re.search(
        r"(?i)\b(?:scan|modify_internal|cartesianfreeze|freeze|fragments|bohrs|bohr)\b",
        outside,
    ):
        raise ValueError("Unsupported ORCA geometry, units or freeze directive")
    masks = np.zeros((len(symbols), 3), dtype=bool)
    blocks = list(re.finditer(r"(?is)\bconstraints\b(.*?)\bend\b", outside))
    if len(re.findall(r"(?i)\bconstraints\b", outside)) != len(blocks):
        raise ValueError("Unterminated ORCA Constraints block")
    for block in blocks:
        body = block.group(1)
        pattern = r"\{\s*([CXYZ])\s+(\d+)(?::(\d+))?\s+C\s*\}"
        if re.sub(pattern, "", body, flags=re.I).strip():
            raise ValueError(
                "Only ORCA Cartesian C/X/Y/Z constraints at initial positions supported"
            )
        for axis, first, last in re.findall(pattern, body, re.I):
            lo, hi = int(first), int(last or first)
            if not 0 <= lo <= hi < len(symbols):
                raise ValueError("ORCA fixed index out of range")
            masks[lo : hi + 1] |= [axis.upper() in ("C", a) for a in "XYZ"]
    atoms = _build(symbols, positions, charge=start.group(1), mult=start.group(2))
    constraints = []
    full = np.flatnonzero(masks.all(axis=1))
    if len(full):
        constraints.append(FixAtoms(indices=full))
    for i in np.flatnonzero(masks.any(axis=1) & ~masks.all(axis=1)):
        constraints.append(FixCartesian(int(i), mask=masks[i]))
    atoms.set_constraint(constraints)
    return atoms


def _cp2k(text):
    records, stack = [], []
    for original in text.splitlines():
        line = re.split(r"[#!]", original, maxsplit=1)[0].strip()
        if not line:
            continue
        if line.startswith("@") or "$" in line or line.endswith("\\"):
            raise ValueError("Expand CP2K preprocessing/continuations before import")
        fields = line.split()
        if fields[0].upper() == "&END":
            if not stack or (len(fields) > 1 and fields[1].upper() != stack[-1][0]):
                raise ValueError("Mismatched CP2K section end")
            stack.pop()
        elif fields[0].startswith("&"):
            record = (fields[0][1:].upper(), fields[1:], [])
            stack.append(record)
            records.append((tuple(item[0] for item in stack), record))
        elif stack:
            stack[-1][2].append(fields)
        else:
            raise ValueError("Unexpected text outside CP2K section")
    if stack:
        raise ValueError("Unterminated CP2K section")

    def sections(*path):
        return [record for key, record in records if key == path]

    def one(*path, required=True):
        matches = sections(*path)
        if len(matches) > 1 or (required and not matches):
            raise ValueError(f"Expected one CP2K {'/'.join(path)} section")
        return matches[0][2] if matches else []

    def values(rows, key, default=None):
        found = [row[1:] for row in rows if row[0].upper() == key]
        if len(found) > 1:
            raise ValueError(f"Repeated CP2K keyword {key}")
        return found[0] if found else default

    def vector(row, *, length=True):
        if row is None:
            raise ValueError("Missing CP2K cell vector")
        factor = 1.0
        if row and row[0].startswith("["):
            unit = row[0].lower()
            row = row[1:]
            if length and unit == "[bohr]":
                factor = Bohr
            elif unit not in (
                ("[angstrom]", "[ang]") if length else ("[deg]", "[degree]")
            ):
                raise ValueError(f"Unsupported CP2K unit {unit}")
        if len(row) != 3:
            raise ValueError("Expected three CP2K vector components")
        return [_number(x) * factor for x in row]

    root = ("FORCE_EVAL", "SUBSYS")
    if len(sections("FORCE_EVAL")) != 1:
        raise ValueError("Expected one CP2K FORCE_EVAL")
    cell_rows = one(*root, "CELL")
    coord_rows = one(*root, "COORD")
    topology = one(*root, "TOPOLOGY", required=False)
    if any(
        row[0].upper()
        in {
            "COORD_FILE_NAME",
            "COORD_FILE_FORMAT",
            "MULTIPLE_UNIT_CELL",
            "CELL_FILE_NAME",
            "CELL_FILE_FORMAT",
        }
        for row in topology + cell_rows
    ):
        raise ValueError("External CP2K geometry or replication must be expanded first")
    if sections("EXT_RESTART"):
        raise ValueError(
            "CP2K EXT_RESTART may replace geometry; expand it before import"
        )
    if sections(*root, "CELL", "CELL_REF"):
        raise ValueError("CP2K CELL_REF unsupported")
    abc = values(cell_rows, "ABC")
    axes = [values(cell_rows, axis) for axis in "ABC"]
    if abc is not None:
        if any(axis is not None for axis in axes):
            raise ValueError("Conflicting CP2K cell definitions")
        angles = values(cell_rows, "ALPHA_BETA_GAMMA", ["90", "90", "90"])
        cell = Cell.fromcellpar(vector(abc) + vector(angles, length=False))
    else:
        cell = Cell([vector(axis) for axis in axes])
    periodic = values(cell_rows, "PERIODIC", ["XYZ"])
    if len(periodic) != 1 or periodic[0].upper() not in {
        "NONE",
        "X",
        "Y",
        "Z",
        "XY",
        "XZ",
        "YZ",
        "XYZ",
    }:
        raise ValueError("Unsupported CP2K PERIODIC value")
    pbc = [axis in periodic[0].upper() for axis in "XYZ"]
    kinds = {}
    for _, args, rows in sections(*root, "KIND"):
        if len(args) != 1 or args[0] in kinds or values(rows, "GHOST") is not None:
            raise ValueError("Ambiguous or ghost CP2K KIND")
        element = values(rows, "ELEMENT", args)
        if len(element) != 1:
            raise ValueError("Invalid CP2K KIND ELEMENT")
        kinds[args[0]] = _symbol(element[0])
    scaled = values(coord_rows, "SCALED")
    if scaled is not None:
        scaled = [x.upper() for x in scaled]
        if scaled not in (
            [],
            ["T"],
            ["TRUE"],
            [".TRUE."],
            ["F"],
            ["FALSE"],
            [".FALSE."],
        ):
            raise ValueError("Unsupported CP2K SCALED value")
    is_scaled = scaled is not None and scaled not in (["F"], ["FALSE"], [".FALSE."])
    unit = values(coord_rows, "UNIT", ["ANGSTROM"])
    if len(unit) != 1 or unit[0].upper() not in {"ANGSTROM", "ANG", "BOHR"}:
        raise ValueError("Unsupported CP2K coordinate unit")
    factor = Bohr if unit[0].upper() == "BOHR" else 1.0
    if is_scaled and factor != 1.0:
        raise ValueError("Conflicting scaled coordinates and Bohr units")
    symbols, positions = [], []
    for row in coord_rows:
        if row[0].upper() in {"SCALED", "UNIT"}:
            continue
        if len(row) != 4:
            raise ValueError("Expected CP2K KIND x y z")
        symbols.append(kinds[row[0]] if row[0] in kinds else _symbol(row[0]))
        positions.append([_number(x) * factor for x in row[1:]])
    if is_scaled:
        positions = np.asarray(positions) @ np.asarray(cell)
    if cell.rank != 3 or cell.volume <= 0:
        raise ValueError("CP2K input requires a non-singular cell")
    dft = one("FORCE_EVAL", "DFT", required=False)
    charge = values(dft, "CHARGE", ["0"])
    mult = values(dft, "MULTIPLICITY")
    atoms = _build(
        symbols,
        positions,
        cell=cell,
        pbc=pbc,
        charge=charge[0],
        mult=mult[0] if mult else None,
    )
    # CP2K defines COMPONENTS_TO_FIX in fractional coordinates.
    masks = np.zeros((len(atoms), 3), dtype=bool)
    for path, record in records:
        if "CONSTRAINT" not in path:
            continue
        if path == ("MOTION", "CONSTRAINT"):
            if record[2]:
                raise ValueError("Unsupported CP2K CONSTRAINT keyword")
        elif path == ("MOTION", "CONSTRAINT", "FIXED_ATOMS"):
            rows = record[2]
            if any(row[0].upper() not in {"LIST", "COMPONENTS_TO_FIX"} for row in rows):
                raise ValueError("Unsupported CP2K FIXED_ATOMS keyword")
            components = values(rows, "COMPONENTS_TO_FIX", ["XYZ"])
            if len(components) != 1 or not re.fullmatch(
                r"[XYZ]+", components[0].upper()
            ):
                raise ValueError("Invalid CP2K COMPONENTS_TO_FIX")
            indices = []
            for row in rows:
                if row[0].upper() != "LIST":
                    continue
                for token in row[1:]:
                    match = re.fullmatch(r"(\d+)(?:\.\.(\d+))?", token)
                    if not match:
                        raise ValueError(f"Unsupported CP2K atom range {token!r}")
                    lo = int(match.group(1))
                    hi = int(match.group(2) or lo)
                    if not 1 <= lo <= hi <= len(atoms):
                        raise ValueError("CP2K fixed atom index out of range")
                    indices.extend(range(lo - 1, hi))
            if not indices:
                raise ValueError("CP2K FIXED_ATOMS requires LIST")
            masks[indices] |= [axis in components[0].upper() for axis in "XYZ"]
        else:
            raise ValueError(f"Unsupported CP2K constraint section {'/'.join(path)}")
    constraints = []
    full = np.flatnonzero(masks.all(axis=1))
    if len(full):
        constraints.append(FixAtoms(indices=full))
    for i in np.flatnonzero(masks.any(axis=1) & ~masks.all(axis=1)):
        constraints.append(FixScaled(int(i), mask=masks[i]))
    atoms.set_constraint(constraints)
    return atoms


def read_structure(path: str | Path, index=-1, **kwargs):
    """Read atomistic structure(s) without changing PBC or model task."""
    source = Path(path).expanduser()
    suffix = source.suffix.lower()
    if suffix == ".pdf":
        raise ValueError("PDF is a document; export XYZ/CIF/POSCAR/PDB instead")
    if suffix in CUSTOM_SUFFIXES:
        if kwargs:
            raise ValueError(
                "ASE reader options unsupported for quantum chemistry inputs"
            )
        content = source.read_text(encoding="utf-8")
        if suffix in {".gjf", ".com"}:
            atoms = _gaussian(content)
        elif re.search(r"(?im)^\s*&(?:GLOBAL|FORCE_EVAL)\b", content):
            atoms = _cp2k(content)
        elif suffix == ".inp" and re.search(r"(?im)^\s*(?:!|%|\*\s*xyz)", content):
            atoms = _orca(content)
        else:
            raise ValueError("Unrecognized CP2K/ORCA input")
        atoms = canonical_constraints(_validate(atoms))
        if index == ":" or isinstance(index, slice):
            return [atoms][slice(None) if index == ":" else index]
        if index not in (-1, 0):
            raise IndexError("Input contains exactly one structure")
        return atoms
    if "format" not in kwargs:
        if suffix in {".vasp", ".poscar", ".contcar"} or source.name.upper().startswith(
            ("POSCAR", "CONTCAR")
        ):
            kwargs["format"] = "vasp"
        elif suffix in {".xyz", ".extxyz"}:
            kwargs["format"] = "extxyz"
        elif suffix == ".pdb":
            kwargs["format"] = "proteindatabank"
    result = io.read(source, index=index, **kwargs)
    if isinstance(result, list):
        return [canonical_constraints(_validate(atoms)) for atoms in result]
    return canonical_constraints(_validate(result))


def prepare_structure(
    source: str | Path,
    destination: str | Path,
    *,
    pbc: str | None = None,
    cell=None,
    freeze_indices: str | None = None,
) -> Atoms:
    """Explicitly supplement geometry, preserving existing freezes and atom order.

    Input coordinates are Cartesian and are not scaled when the cell changes.
    Added indices are one-based; no existing constraint is removed.
    """
    atoms = read_structure(source).copy()
    output = Path(destination).expanduser()
    if output.suffix.lower() != ".traj":
        raise ValueError(
            "Prepared structures must use .traj to preserve constraints/PBC"
        )
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    if cell is not None:
        if len(cell) not in (3, 6, 9):
            raise ValueError("--cell requires 3, 6 or 9 values")
        if not np.isfinite(cell).all():
            raise ValueError("Non-finite cell")
        if atoms.constraints:
            raise ValueError(
                "Changing the cell of a constrained input is ambiguous; prepare cell first"
            )
        atoms.set_cell(
            Cell(np.reshape(cell, (3, 3))) if len(cell) == 9 else Cell.new(cell),
            scale_atoms=False,
        )
    if pbc is not None:
        if pbc not in {"none", "x", "y", "z", "xy", "xz", "yz", "xyz"}:
            raise ValueError("Invalid explicit PBC")
        atoms.pbc = [axis in pbc for axis in "xyz"]
    if freeze_indices is not None:
        indices = set()
        for token in freeze_indices.split(","):
            match = re.fullmatch(r"(\d+)(?:-(\d+))?", token.strip())
            if not match:
                raise ValueError("Expected comma-separated 1-based atom indices/ranges")
            lo = int(match.group(1))
            hi = int(match.group(2) or lo)
            if not 1 <= lo <= hi <= len(atoms):
                raise ValueError("Frozen atom index out of range")
            indices.update(range(lo - 1, hi))
        # Merge whole-atom FixAtoms to avoid double-counting frozen DOF.
        others = []
        for constraint in atoms.constraints:
            if type(constraint) is FixAtoms:
                indices.update(map(int, constraint.get_indices()))
            else:
                if indices.intersection(map(int, constraint.get_indices())):
                    raise ValueError(
                        "Added freeze overlaps a partial or other existing constraint"
                    )
                others.append(constraint)
        atoms.set_constraint([*others, FixAtoms(indices=sorted(indices))])
    _validate(atoms)
    if atoms.pbc.any() and atoms.cell.rank != 3:
        raise ValueError(
            "Prepared periodic geometry requires three independent cell vectors"
        )
    # Use a new file only, preserving the original input.
    io.write(output, atoms, format="traj")
    return atoms

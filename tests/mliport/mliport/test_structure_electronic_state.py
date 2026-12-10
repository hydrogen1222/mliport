"""Charge/multiplicity declared by an input file never vanish silently.

UMA ``omol`` consumes total charge and spin multiplicity.  Every other task
has no such input, so a non-neutral or open-shell declaration must be refused
unless the user states the matching option explicitly.
"""

from __future__ import annotations

import pytest

from mliport.runners.singlepoint import SinglePointRunner
from mliport.structure_io import read_structure
from tests.mliport.mliport.test_structure_matrix_run import (
    MOLECULAR_TASKS,
    PERIODIC_TASKS,
    _Wrapper,
)

STATES = [(0, 1), (1, 1), (0, 2), (-1, 3)]


def _orca(charge, mult):
    return "! PBE\n* xyz %d %d\nH 0 0 0\nH 0 0 0.74\n*\n" % (charge, mult)


def _gaussian_molecule(charge, mult):
    return "#p opt\n\nt\n\n%d %d\nH 0 0 0\nH 0 0 0.74\n\n" % (charge, mult)


def _gaussian_periodic(charge, mult):
    return "#p opt\n\nt\n\n%d %d\nCu 0 0 0\nTv 3.6 0 0\nTv 0 3.6 0\nTv 0 0 3.6\n\n" % (
        charge,
        mult,
    )


def _cp2k_periodic(charge, mult):
    return f"""&FORCE_EVAL
  &DFT
    CHARGE {charge}
    MULTIPLICITY {mult}
  &END DFT
  &SUBSYS
    &CELL
      ABC 3.6 3.6 3.6
    &END CELL
    &COORD
      Cu 0 0 0
    &END COORD
  &END SUBSYS
&END FORCE_EVAL
"""


MOLECULAR_FILES = {"orca.inp": _orca, "gaussian.gjf": _gaussian_molecule}
PERIODIC_FILES = {"gaussian.gjf": _gaussian_periodic, "cp2k.inp": _cp2k_periodic}


def _prepare(tmp_path, name, text, task, **options):
    path = tmp_path / name
    path.write_text(text)
    runner = SinglePointRunner(
        _Wrapper(task), output_dir=tmp_path / "o", verbose=False, **options
    )
    return runner._prepare_atoms(read_structure(path))


def _cases():
    for task in MOLECULAR_TASKS:
        for name, make in MOLECULAR_FILES.items():
            for state in STATES:
                yield task, name, make, state
    for task in PERIODIC_TASKS:
        for name, make in PERIODIC_FILES.items():
            for state in STATES:
                yield task, name, make, state


CASES = list(_cases())


@pytest.mark.parametrize(
    ("task", "name", "make", "state"),
    CASES,
    ids=[f"{t}-{n.split('.')[0]}-q{s[0]}m{s[1]}" for t, n, _, s in CASES],
)
def test_declared_state_is_consumed_or_refused(tmp_path, task, name, make, state):
    charge, mult = state
    text = make(charge, mult)
    if task == "omol":
        atoms = _prepare(tmp_path, name, text, task)
        assert atoms.info["charge"] == charge
        assert atoms.info["spin"] == mult
        return
    if state == (0, 1):
        atoms = _prepare(tmp_path, name, text, task)
        assert atoms.info.get("spin") is None
        return
    with pytest.raises(ValueError, match=r"charge|multiplicity"):
        _prepare(tmp_path, name, text, task)
    # An explicit option is the user's statement that the model reads it.
    atoms = _prepare(
        tmp_path, name, text, task, charge=charge, spin=0 if mult > 1 else None
    )
    assert atoms.info["charge"] == charge


def test_explicit_options_override_the_file_for_omol(tmp_path):
    atoms = _prepare(tmp_path, "orca.inp", _orca(1, 2), "omol", charge=-1, spin=3)
    assert (atoms.info["charge"], atoms.info["spin"]) == (-1, 3)

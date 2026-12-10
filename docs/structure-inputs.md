# Structure inputs

A structure file carries four independent pieces of information: the **geometry**,
the **periodicity** (PBC), the **frozen atoms** and, for molecules, the
**charge and spin multiplicity**. mliport reads all four with one reader and
keeps whatever the file states. It never lets the file suffix choose a model, and
it never changes the periodicity silently. The model `task` then decides which
kind of system it accepts, and a mismatch stops the run before any calculation.

Every combination in the tables below is exercised by the test suite
(`test_structure_matrix_*`): each format is written with each periodicity and
freeze pattern it can express, read back, and run through single point,
optimization and MD with a stub calculator.

## Formats

| Format | Periodicity it can express | Frozen atoms it can express |
|---|---|---|
| `POSCAR`, `CONTCAR`, `*.vasp` | 3D only | selective dynamics: whole atoms or components, **fractional** axes |
| `*.cif`, `*.mcif` | 3D only | none |
| `*.xyz` (plain) | none (isolated) | none |
| `*.extxyz` | any, from the header (`pbc="T T F"`) | `move_mask`: whole atoms or components, **Cartesian** axes |
| `*.traj` | any, preserved | any ASE constraint that can be serialized |
| `*.pdb` | 3D (from `CRYST1`) or none | none |
| Gaussian `*.gjf`, `*.com` | 3D, 2D or none (`Tv` lines) | whole atoms only (freeze flag `-1`) |
| CP2K `*.inp`, `*.restart` | from `&CELL` / `PERIODIC` (a molecule in a box is periodic `NONE`) | `FIXED_ATOMS` with `COMPONENTS_TO_FIX`: whole atoms or components, **fractional** axes |
| ORCA `*.inp` | none | `{ X i C }`, `{ C i C }`: whole atoms or components, Cartesian axes |
| `*.pdf` | rejected (a document, not a structure) | rejected |

The quantum-chemistry readers accept explicit, self-contained coordinates
(Cartesian, plus scaled coordinates in CP2K), including both `* xyz` and
`*xyz` in ORCA. They do not run or reproduce the DFT settings. Syntax that would
make mliport guess is rejected instead: CP2K `@INCLUDE` and external coordinate
files, ORCA `xyzfile`, `int` and `gzmt`, `%coords`, and Gaussian z-matrices.

!!! note "Fractional versus Cartesian axes"
    POSCAR and CP2K freeze components along the **cell vectors**; extXYZ and
    ORCA freeze along **x, y, z**. For an axis-aligned cell they agree. For a
    tilted cell they do not, and mliport keeps each file's own meaning. Whole-atom
    freezing is identical in all formats.

## Which systems each task accepts

`task` is a periodicity hint. The run gate compares it with the file:

| Task | Needs |
|---|---|
| UMA `omat`, `oc20`, `oc25`, `odac`, `omc`; any other backend's `bulk` | fully periodic (`T T T`) with a valid cell |
| UMA `omol`; any other backend's `molecule` | no periodicity (`F F F`) |

So a slab written as POSCAR or CIF (a 3D cell with vacuum) is a normal periodic
system and runs with `oc20`, `omat` or `bulk`. A 2D-periodic `T T F` file is read
and kept, but is refused by every task, because no model has been validated for
it. A molecule placed in a POSCAR box is periodic by file definition, so it is
refused by `omol` and `molecule`; give such a molecule as XYZ, extXYZ with
`pbc="F F F"`, Gaussian, ORCA or CP2K with `PERIODIC NONE`, or declare it
explicitly with `mliport structure --pbc none` (below).

UMA is one model with several task heads, so one checkpoint serves both kinds of
system, but a head is not interchangeable with another and energies from
different tasks are not comparable.

## Which runs accept which freezes

| Run | Frozen atoms |
|---|---|
| Single point | any (forces are the raw forces) |
| Optimization, positions only | any |
| Cell optimization (`--cell-opt`) | none; periodic tasks only |
| MD (`nve`, `langevin`, `bussi`) | none, whole atoms, or one Cartesian component mask; mixed or fractional masks are refused |
| NEB | whole atoms |
| Conformer search | whole atoms |
| Native GPUMD (NEP) | none; fully periodic only |

A refused combination is reported with the reason and nothing is calculated.

## Frozen slab recipe

Freeze the bottom layers in the file and relax with a fixed cell:

```bash
mliport opt POSCAR --model-type uma --model uma-s-1p2.pt --task oc20 --no-cell-opt
```

The same works from a CP2K `structure.inp` (`&FIXED_ATOMS`) or an extXYZ
`move_mask`. In POSCAR, mark the frozen atoms `F F F` with selective dynamics;
no extended XYZ is needed.

## Constraints are normalized

An extXYZ file stores one constraint per atom. After reading, equivalent
constraints are merged: all fully frozen atoms become one whole-atom constraint
and atoms with the same component mask share one constraint. This is exact (the
effect on any displacement is unchanged), idempotent, and lets MD recognize the
simple cases it supports.

## Preparing a structure explicitly

When a file cannot say what you mean (a molecule in a POSCAR box, a `T T F` slab
you want to treat as 3D periodic with vacuum, a CIF with no freeze mask),
`mliport structure` writes a new `.traj` with the change made explicit. Nothing
is guessed at run time; the changed periodicity or freeze is in a file you can
inspect.

```bash
# molecule written as a POSCAR box: make it isolated for omol / molecule tasks
mliport structure mol.vasp --pbc none --output mol.traj

# a CIF slab: freeze atoms 1-100 (one-based) for a fixed-bottom relaxation
mliport structure slab.cif --freeze-indices 1-100 --output slab.traj

# an XYZ molecule placed in a 15 Å box and treated as periodic
mliport structure molecule.xyz --cell 15 15 15 --pbc xyz --output periodic.traj
```

`--pbc` takes `none` or the periodic axes (`x`, `xy`, `xyz`, ...). `--cell` takes
3 lengths, 6 cell parameters or 9 row-major vectors; Cartesian positions are not
scaled with the cell. `--freeze-indices` adds whole-atom freezes and merges them
with existing ones. The command refuses to overwrite its output, to change the
cell of an input that already has constraints, and to make a structure periodic
without three independent cell vectors. When you make a slab periodic along the
vacuum direction, the vacuum gap must be wide enough that the slab does not
interact with its own image.

## Outputs

`structure.traj` always keeps periodicity, charge, spin and every serializable
constraint. `CONTCAR` is a VASP-shaped compatibility file: it cannot represent
isolated molecules, and it cannot carry component freezes written in Cartesian
axes. When the input freeze cannot be written faithfully, mliport writes no
CONTCAR, logs a warning and emits a `UserWarning`; use `structure.traj`.

## Charge and spin

Gaussian and ORCA files declare charge and spin multiplicity, and mliport keeps
them. UMA `omol` consumes both (the multiplicity is passed to the model).
Other tasks do not consume them: a file that declares a nonzero charge or a
multiplicity above 1 is refused unless you pass `--charge` / `--spin` explicitly,
so a charged or open-shell system is never computed as neutral by accident. For
generic backends `--spin` is the number of unpaired electrons.

## Related

- [Optimization](workflows/optimization.md): fixed-cell and frozen-atom relaxation
- [Batch](workflows/batch.md): structure discovery in a directory

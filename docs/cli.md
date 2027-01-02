# CLI reference

mliport is a command-line tool. Every calculation starts with
`mliport <command>`, where the command selects the workflow. This page
lists all commands and their most important options. For detailed
physics and worked examples, see each workflow's own page.

## Global options

These appear before the command name:

```bash
mliport [--version] [--settings PATH] <command> ...
```

| Flag | Meaning |
|---|---|
| `--version` | Print version and exit |
| `--settings PATH` | Use one explicit `settings.ini` (see [Configuration](configuration.md)) |

## Calculation commands

### `mliport run`

Run a calculation from an INCAR-style input file. Everything — model,
structure, calc type, and all options — lives in one file.

```bash
mliport run --incar INCAR.mliport --output runs/my-calc
```

| Option | Required | Description |
|---|---|---|
| `--incar` | yes | Path to the INCAR-style parameter file |
| `--output` | yes | Output directory |
| `--overwrite` | — | Allow overwriting existing output |

### `mliport sp`

Single-point energy, forces, and stress.

```bash
mliport sp structure.vasp --model model.pt --model-type mace --task bulk \
  --output runs/sp-001
```

Key options:

| Option | Default | Description |
|---|---|---|
| `--model` | — | Path to model file (required) |
| `--model-type` | — | Backend: `uma`, `mace`, `dpa`, `grace`, `nep` (required) |
| `--task` | — | Model head: `omat`, `omol`, `oc20`, etc. |
| `--head` | — | DPA multi-task head |
| `--device` | `auto` | `auto`, `cuda`, `cpu`, `cuda:N` |
| `--output` | — | Output directory (required) |
| `--write-outcar` | `true` | Write VASP-style OUTCAR |
| `--write-xdatcar` | `true` | Write a VASP-style XDATCAR |
| `--write-trajectory` | `true` | Keep the ASE `structure.traj` |

### `mliport opt`

Geometry optimization (atomic positions; optionally cell).

```bash
mliport opt structure.vasp --model model.pt --model-type mace --task bulk \
  --fmax 0.01 --output runs/opt-001
```

| Option | Default | Description |
|---|---|---|
| `--optimizer` | `FIRE` | Algorithm: `FIRE`, `BFGS`, `LBFGS` |
| `--fmax` | 0.05 | Force convergence in eV/Å |
| `--max-steps` | 500 | Maximum optimization steps |
| `--cell-opt` | off | Also optimize cell shape/volume |
| `--fix-symmetry` | off | Preserve space-group symmetry during relaxation |

### `mliport md`

Molecular dynamics.

```bash
mliport md structure.vasp --model model.pt --model-type mace --task bulk \
  --ensemble NVT --temp 600 --steps 50000 --output runs/md-001
```

| Option | Default | Description |
|---|---|---|
| `--ensemble` | `NVT` | `NVT`, `NVE`, or `NPT` |
| `--temp` | 300 | Temperature in K |
| `--timestep` | 1.0 | Timestep in fs |
| `--steps` | 1000 | Number of MD steps |
| `--thermostat` | `LANGEVIN` | `LANGEVIN`, `BUSSI`, `NHC` |
| `--friction` | 0.001 | Langevin friction in 1/fs |
| `--bussi-tau` | 1000 | Bussi/CSVR coupling time in fs |
| `--nhc-tdamp` | 100 | NHC thermostat damping time in fs |
| `--save-interval` | 10 | Save every *n*-th step |
| `--raw-forces-storage` | `json` | `json` or `binary`: how the raw (unprojected) forces are stored in `raw/trajectory.traj` (see [Output files](outputs.md#molecular-dynamics)) |
| `--equilibration-steps` | 0 | Steps before production begins |
| `--pre-relax` | auto | Quick position relaxation before MD |

**NPT-only options** (requires UMA, MACE, GRACE, or DPA):

| Option | Default | Description |
|---|---|---|
| `--pressure-gpa` | 0.0 | Target pressure in GPa |
| `--npt-tdamp` | 100 | MTK thermostat damping in fs |
| `--npt-pdamp` | 1000 | MTK barostat damping in fs |

### `mliport neb`

Nudged elastic band for transition-state search.

```bash
mliport neb --initial initial.vasp --final final.vasp \
  --model model.pt --model-type mace --task bulk --output runs/neb-001
```

| Option | Default | Description |
|---|---|---|
| `--images` | 7 | Intermediate images (endpoints not counted) |
| `--climb` | off | Enable climbing-image NEB |
| `--method` | `improvedtangent` | NEB method |
| `--interpolation` | `linear` | `linear` or `idpp` |
| `--fmax` | 0.03 | Force convergence in eV/Å |
| `--max-steps` | 1000 | Maximum NEB steps |
| `--endpoint-policy` | `validate` | `validate` (require relaxed endpoints) or `relax` (relax them first) |

### `mliport confsearch`

Configuration search (adsorbate placement + multi-cycle anneal + quench).

```bash
mliport confsearch run --slab slab.vasp --molecule adsorbate.xyz --n-starts 8 \
  --model model.pt --model-type mace --task bulk --output runs/cs-001
```

Mode A takes prepared slab+adsorbate files as positional arguments together with
`--adsorbate-indices`; see [Configuration search](workflows/confsearch.md).

Subcommands: `run`, `place`, `resume`, `extend`, `merge`, `export`.

### `mliport batch`

Batch single-point or optimization on many structures.

```bash
mliport batch structures/ --calc-type sp --pattern '*.cif' \
  --model model.pt --model-type mace --task bulk --output runs/batch-sp
```

The positional argument is one input **directory**; `--calc-type` selects the
calculation (`sp` or `opt`) and `--pattern` the file glob.

| Option | Default | Description |
|---|---|---|
| `--calc-type` | `sp` | `sp` or `opt` |
| `--pattern` | auto | File glob inside the input directory; when omitted mliport discovers CIF, XYZ, VASP and POSCAR files |
| `--resume` | off | Skip already-computed structures |

## Analysis

```bash
mliport analyze <run-directory-or-trajectory> <task> [options]
```

The source (run directory or trajectory file) comes **before** the task name.

| Task | Description | Key required options |
|---|---|---|
| `validate` | Trajectory metadata and eligibility | — |
| `thermo` | Temperature, energy drift, pressure | — |
| `rdf` | Radial distribution function | `--center`, `--neighbor` |
| `rmsd` | Periodic-displacement RMSD/RMSF | — |
| `msd` | Mean squared displacement | `--mobile` |
| `transport` | Tracer diffusivity and NE conductivity | `--mobile`, `--charge`, `--fit-start-ps` |
| `density` | 3-D number-density map | `--mobile` |
| `arrhenius` | Arrhenius fit from D(T) data | `--temperature` (×N), `--diffusivity` (×N) |
| `electrolyte` | GEMDAT site analysis | `--mobile` |
| `vacf` | Velocity autocorrelation | — |
| `spectrum` | Vibrational spectrum from VACF | — |

See [Analysis](analysis/index.md) for full details on each task.

## Utility commands

### `mliport config`

Manage configuration. Subcommands: `show`, `paths`, `init`, `validate`, `explain`, `schema`.

### `mliport template`

Generate an INCAR template for a given calc type.

```bash
mliport template md > INCAR.mliport
```

### `mliport doctor`

Check installation and hardware.

```bash
mliport doctor --engine mace --device auto
```

| Option | Description |
|---|---|
| `--engine` | Probe a specific backend |
| `--device` | Probe a specific device |
| `--json` | Machine-readable JSON output |

### `mliport setup`

Detect NVIDIA GPUs and print the exact torch version and install commands for
your card. It does not install anything; backend environments are built by
`scripts/install_mliport.sh`.

```bash
mliport setup          # human-readable report
mliport setup --json   # machine-readable
```

### `mliport queue`

Background queue management. Subcommands: `submit`, `start`, `stop`, `status`, `pause`, `resume`.

### `mliport jobs`

List background jobs.

### `mliport kill`

Kill a running background job by ID.

### `mliport clean`

Remove intermediate files from a completed run.

### `mliport convert-xdatcar`

Convert between trajectory formats (XDATCAR ↔ ASE `.traj`); see [Outputs](outputs.md).

### `mliport convert-npz`

Turn a delta-encoded LAMMPS `.npz` trajectory into a `.lammpstrj` file that
OVITO and VMD can open.

```bash
mliport convert-npz nvt.all.npz --data system.data
```

This writes `nvt.all.lammpstrj` (`-o` changes the name). The `.npz` must hold:

| Key | Shape | Content |
|---|---|---|
| `step` | `(T,)` | MD step of each frame |
| `box` | `(T, 3, 2)` | orthogonal box bounds `lo hi`, Å |
| `x0` | `(N, 3)` | first frame, integers in 0.001 Å |
| `delta` | `(T-1, N, 3)` | change from the previous frame, integers in 0.001 Å |

The file stores no elements. `--data` takes them from a LAMMPS data file with a
`Masses` section, matching atoms by ID; a warning is printed if its coordinates
do not fit the first frame. Without `--data` all atoms have type 1.

Coordinates are written unwrapped, and the box as periodic in all directions. To
fold atoms back into the box, use *Wrap at periodic boundaries* in OVITO or
`pbc wrap -all` in the VMD Tk console.

### `mliport convert-hdf5`

The same for HDF5 trajectories.

```bash
mliport convert-hdf5 nvt.h5 --data system.data
```

Two layouts are recognised from the contents:

- **H5MD**, which LAMMPS writes with `dump ... h5md`. Save at least
  `position image species`:
  `dump 1 all h5md 1000 nvt.h5 position image species`.
  `image` is needed to unwrap the coordinates; without it they are written as
  stored. With `species` the atom types are kept, and `--data` also works for a
  part of the system, such as a Li-only dump. If the file holds several particle
  groups, choose one with `--group`.
- **`step`, `box`, `x0`, `delta`** as in `convert-npz`, in the root or in one
  group of the file.

Any other file is refused with a list of what it contains. Lengths are taken as Å
unless the file names a unit. H5MD stores no lower corner of the box, so the box
starts at 0 and may be shifted against the atoms; folding the atoms back as
described above removes the shift.

### `mliport structure`

Rewrite a structure with an explicit PBC, cell or freeze set. The input file is
a positional argument and `--output` is required; see
[Structure inputs](structure-inputs.md).

### `mliport state`

Inspect or migrate the state directory. Subcommands: `path`, `migrate`.

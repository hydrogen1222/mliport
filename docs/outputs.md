# Output files

Each run leaves two kinds of files. The first kind looks like VASP's, so existing
habits and tools carry over. The second kind is JSON that records what actually
happened, and it is the one to trust when the two disagree.

mliport is not VASP and its files are not numerically VASP-equivalent: there is no
SCF, no k-point mesh, no ENCUT or POTCAR, and the absolute energies belong to the
model that produced them, not to a DFT calculation. `OUTCAR` is a report for people
and for tools that read VASP output; the machine-readable truth is in the JSON.

## Single point and relaxation

Written directly into the output directory:

```text
OUTCAR                  VASP-like report of energy, forces and stress
OSZICAR                 per-step energy and force trace (relaxation only)
CONTCAR                 final structure (a copy of the input for a single point)
structure.traj          ASE trajectory with the constraints and the cell
optimization.log        FIRE/BFGS convergence trace (relaxation only)
mliport_results.json    results plus the model's identity
resolved_config.json    the configuration, with the source of every value
run.log                 live log of the run
```

`mliport_results.json` keeps the physics under `calculation.results` (energy,
energy per atom, forces and their statistics, stress and pressure), the structure
under `calculation.system`, and for a relaxation the convergence record under
`calculation.optimization` (`converged`, `nsteps`, `fmax_threshold`).

A run takes a lock on its output directory while it works, and refuses a directory
that already holds results (an earlier run, or VASP's own `OUTCAR` / `CONTCAR`)
unless you pass `--overwrite`.

`mliport run` writes into `results/` in the folder that holds the INCAR (see the
task folder in [Configuration](configuration.md)); `--output` or `OUTPUT_DIR`
still choose another directory. The other subcommands keep writing into the
current directory unless told otherwise.

## Molecular dynamics

MD separates the lossless data from the VASP-style exports:

```text
raw/trajectory.traj     canonical ASE trajectory
raw/md.csv              per-frame scalars: energy, temperature, ...
raw/mliport_results.json
vasp/OUTCAR, vasp/CONTCAR, vasp/XDATCAR
artifacts.json          manifest: files, units, observable definitions, hashes
resolved_config.json
run.log
```

This is the layout of the ASE-driven MD runner. `NEP_RUNTIME=gpumd` runs GPUMD
as one native process for the whole run and writes `manifest.json`,
`trajectory.extxyz` and the untouched raw files under `native/` instead; that
layout is described in [NEP](backends/nep.md).

`artifacts.json` states its units and what each observable means, including
`forces_raw_eV_A` against `forces_applied_eV_A` (after constraints) and
configurational against total stress. An ASE trajectory from any run can be turned
into a standard XDATCAR with `mliport convert-xdatcar`.

**Raw-force storage.** By default the raw (unprojected) forces are written as
`atoms.info["forces_raw_eV_A"]`, which ASE stores as JSON text, so on large cells
they take about 2.6 times the space of the same array in binary (6500 atoms:
about 415 kB against 156 kB per frame). `--raw-forces-storage binary` (INCAR
`RAW_FORCES_STORAGE = binary`) instead writes them as one exact float64 field,
`mliport_raw_forces_v1` (shape `(natoms, 3)`, eV/Å), inside the same frame. The
trajectory is about 35% smaller and the values are bit-identical. Plain
`ase.io.read` still returns the structure, momenta and the constraint-applied
forces, but not the raw forces; read those with mliport:

```python
from mliport.trajectory_forces import read_raw_forces, read_frames_with_raw_forces

raw = read_raw_forces("raw/trajectory.traj", -1)          # last frame, (natoms, 3)
frames = read_frames_with_raw_forces("raw/trajectory.traj", ":")
frames[0].info["forces_raw_eV_A"]                         # restored for both modes
```

Both functions also read older trajectories written in the default JSON mode.
The mode is explicit and recorded in `raw_forces_storage` of the run provenance;
appending frames with a different mode to an existing trajectory is refused.
`mliport md` prints an approximate trajectory size before the run starts.

**NPT runs** change the cell, which a standard XDATCAR cannot represent, so
`vasp/XDATCAR` is not written (the reason is logged). `raw/trajectory.traj`
keeps the cell and momenta of every frame, `raw/md.csv` adds the volume and the
total pressure (kinetic term included), and the manifest marks the trajectory
variable-cell and not transport-eligible. See [MD](workflows/md.md).

**XDATCAR PBC limitation:** standard VASP XDATCAR cannot encode the ASE
`pbc` mask. For a non-3D-periodic MD input, the export warns that the mask
is lost, while `artifacts.json` records the original `trajectory.pbc` array.
When loading a matching mliport `vasp/XDATCAR`, the analysis reader restores
that mask from the manifest. A standalone or older XDATCAR without matching
source-PBC metadata has **unverified PBC**; even if ASE parses it with
`pbc=[True,True,True]`, mliport does not certify it for bulk RDF/MSD or
transport. Analyze the original `raw/trajectory.traj` when available.

## NEB

```text
neb_results.json        energies, forces, convergence, barrier numbers
run_context.json        the run's identity, including gradient_preflight
resolved_config.json
artifacts.json
checkpoints/            complete-band checkpoints (band.traj + checkpoint.json)
vasp_path/              one POSCAR per image, for VASP-style NEB tools
```

## Analysis

`mliport analyze` writes under `<run>/analysis/<task>/<analysis-id>/`: JSON, CSV
and, where a figure makes sense, PNG and SVG, together with the provenance of the
analysis itself. See [Analysis](analysis/index.md).

## Units

| Quantity | Unit |
|---|---|
| time | fs |
| length | Å |
| energy | eV |
| force | eV/Å |
| stress | eV/Å³ |
| pressure | GPa |
| temperature | K |

## Provenance

`resolved_config.json` records, for every resolved key, its value and the layer it
came from (built-in default, settings, alias, profile, INCAR or command line). A
run can be reproduced or audited from it without guessing.

The result and context records add:

- **the model's identity**: `model_type`, path, task, head, dtype, backend and
  framework versions, and `model_sha256` when available;
- **the device**, requested and actually used, including the physical GPU UUID
  when it is known;
- **the software commit** of mliport that produced the run;
- **hashes** of the input structure, model and artifacts, which analysis and
  validation evidence rely on.

### Requested versus actual device

A run requested on `cuda:0` may report a different visible index or a UUID as the
actual device. Use the recorded actual device in a methods section. If it says
`unknown`, don't claim a specific GPU for that record.

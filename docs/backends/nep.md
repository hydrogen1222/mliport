# NEP (Calorine / native GPUMD)

NEP (neuroevolution potential) is a potential *family*, not one model. You
supply a `nep.txt` trained for your elements and conditions; mliport does not
ship, download or train one, and it cannot tell you whether a given `nep.txt`
is accurate for your material. Everything below assumes you have such a file.

Unlike the other backends, NEP has **three execution runtimes**. You must
choose one:

| `NEP_RUNTIME` | Device | Implementation | Numeric precision | One GPU call = |
|---|---|---|---|---|
| `ase` | `cpu` | `calorine.calculators.CPUNEP` | float64 | one in-process evaluation |
| `ase` | `cuda[:N]` | `calorine.calculators.GPUNEP` | float32 | **one spawned `gpumd` process** |
| `gpumd` | `cuda[:N]` | native `gpumd` process | float32 | the whole run |
| `wpe` | `cuda[:N]` | native `gpumd-wpe` process, see [WPE](#wpe-a-faster-engine-for-native-gpumd) | float32 | the whole run |

mliport never infers the runtime, never derives it from the device, and never
falls back from one to the other. They differ in precision, in cost model and
in which workflows they can perform, so a silent switch would make two runs
that look identically configured non-comparable.

`NEP_RUNTIME=gpumd` with `DEVICE=cpu` is rejected: there is no CPU native path
in this implementation, and downgrading the request to `CPUNEP` would change
the precision behind your back.

## Installation

<!-- BEGIN GENERATED: environment -->
| Environment | Python | Runtime stack |
|---|---|---|
| `.venv-nep` | 3.10, 3.11, 3.12, 3.13 | `calorine @ git+https://gitlab.com/materials-modeling/calorine.git@aac49837b1fc82a9c26f6b39bcc048bafb23efe5` (NumPy/ASE, resolved by the installer; gpumd built with CUDA Toolkit 12.9) |

```bash
./scripts/install_mliport.sh --engines nep --device auto
```
<!-- END GENERATED -->

## Pinned profiles

<!-- BEGIN GENERATED: profiles -->
| Profile | Identity | dtype | task | head | model SHA-256 |
|---|---|---|---|---|---|
<!-- END GENERATED -->

NEP lives in its own environment because Calorine is a compiled extension. The
installer above creates it with the pinned `calorine` **and** an editable
mliport, so `.venv-nep/bin/mliport` exists. By hand, the equivalent is one
resolver run from the repository root (an environment without mliport has no
`mliport` command and cannot run `doctor`):

```bash
uv venv .venv-nep --python 3.12
uv pip install --python .venv-nep/bin/python -e './mliport[analysis-all]' \
  'calorine @ git+https://gitlab.com/materials-modeling/calorine.git@aac49837b1fc82a9c26f6b39bcc048bafb23efe5'
```

PyPI's newest Calorine release is 4.1 and cannot parse `format_version 1`
model files; the installer pins the upstream commit above (its version string
is still 4.1, and the commit is recorded in provenance).

The native runtime additionally needs the `gpumd` executable, which is *not*
installed by the mliport installer. Build it with the bundled script (it needs
a CUDA toolkit and a matching `-arch=sm_XX` for your GPU):

```bash
./scripts/build_gpumd.sh                 # clones GPUMD at the tested commit
./scripts/build_gpumd.sh --source DIR    # builds an existing checkout as-is
```

The script stops if `nvcc` is missing or is CUDA 13+ on Maxwell/Pascal/Volta
(CUDA 13 dropped those architectures; a V100 needs a CUDA 12.x toolkit), maps
the compute capability from `nvidia-smi`, runs `make clean` then
`make gpumd CUDA_ARCH=-arch=sm_XX -j`, checks `ldd` for missing libraries, and
installs the binary to `<repo>/.gpumd/gpumd` with commit/toolkit/architecture/
SHA-256 in `<repo>/.gpumd/gpumd.json`. The tested commit is
`f5fce15f90e79d36c1e9a23b308b4b0d8c17f597` (2027-01-01 GPUMD master; if it
fails the fallback tested on the V100 is `aa63ffdd60dc57c03b5641a9b29eb329514452c9`).
Passing `--source DIR` never touches the checkout's git state or uncommitted
changes.

Runs and `doctor` use one lookup order: `NEP_GPUMD_COMMAND` /
`--gpumd-command`, then `MLIPORT_GPUMD_COMMAND`, then
`<repo>/.gpumd/gpumd`, then `PATH`. The resolved path and its source are
recorded. Verify both runtimes at once:

```bash
.venv-nep/bin/mliport doctor --engine nep --device cuda:0
```

Without `gpumd`, `--device cpu` still passes (Calorine `CPUNEP` needs none) and
`--device cuda` fails with a message naming the lookup order.

`doctor --engine nep` reports the Calorine/ASE versions, the resolved `gpumd`
path/source and SHA-256, and the first lines of its version banner. On CUDA,
`doctor --engine nep --model nep.txt` also runs one real single point so a
model-format mismatch shows up there.

## WPE: a faster engine for native GPUMD

The [Wisevolve Potential Engine](https://github.com/Wisevolve/Wisevolve-Potential-Engine)
(WPE) replaces GPUMD's own NEP evaluation. It is linked into a separate program,
`gpumd-wpe`. Input, output and workflows are the same as for `NEP_RUNTIME=gpumd`.

You need two things: a checkout of the repository above, and the WPE binary
package from its [Releases page](https://github.com/Wisevolve/Wisevolve-Potential-Engine/releases).
The package is closed source; mliport does not download it. Put both beside the
mliport folder. You do not need to clone GPUMD: the script fetches the version
that fits WPE.

WPE 1.0.0 comes in two builds: **Legacy** (CUDA 12.4, sm_60 to sm_90) and
**Modern** (CUDA 12.8.1, sm_70 to sm_120). Take the one that is not newer than your
CUDA toolkit; for a V100 with CUDA 12.6 that is Legacy.

```bash
./scripts/build_gpumd.sh --wpe ../Wisevolve-Potential-Engine --wpe-lib ../wpe.so
```

`../wpe.so` is the unpacked package, the directory that holds
`lib/libwisevolve_potential.so`. Keep it in place: the program loads the library
from there. Then set

```ini
NEP_RUNTIME = wpe
```

**WPE lags behind GPUMD, so it uses its own GPUMD version.** WPE 1.0.0 needs a
GPUMD from 2026-10-14 to 2026-11-19: GPUMD reformatted its copy of the WPE header
on 2026-11-19, which the build rejects, and changed the force interface on
2026-12-08, which the WPE adapter does not compile against. The script therefore
builds `aa63ffdd60dc57c03b5641a9b29eb329514452c9` (2026-11-06) for WPE and
leaves your newer `.gpumd/gpumd` alone.

**Your model must be a `nep4` or `nep4_zbl` file.** A `format_version 1` file,
such as the current NEP89, is refused with the command that exports it
(`nep_model_converter.py --reverse`). WPE also needs a three-body `l_max` of 4 and
at most 256 hidden neurons. All of this is checked before the run starts.

mliport looks for the program in `NEP_GPUMD_COMMAND` / `--gpumd-command`, then
`MLIPORT_GPUMD_WPE_COMMAND`, then `<repo>/.gpumd/gpumd-wpe`, then `PATH`. It never
uses a plain `gpumd` instead, and `NEP_RUNTIME=gpumd` refuses a WPE build, so the
recorded runtime is the engine that computed the run. The WPE version and the
SHA-256 of its library are stored in `provenance.json`. Cite
[arXiv:2610.17366](https://doi.org/10.48550/arXiv.2610.17366).

Checked on a Tesla V100 with WPE 1.0.0 and NEP89, 50-atom Li10GeP2S12: energy
within 2e-8 eV/atom and forces within 1.4e-5 eV/Å of native GPUMD. A 400-atom NVE
run took 586 steps/s instead of 63. Loading the library adds a few seconds, so the
gain shows in long runs, not in single points.

## Model file formats

GPUMD has two on-disk NEP formats and the banner does not distinguish them:
legacy `nep4…` files (read by released GPUMD 5.9.1) and `format_version 1`
files whose first line starts with `nep` (read by GPUMD master after
2026-10-22). mliport accepts both, detects the format from the header (never
from the banner), and never converts or switches files by itself. When GPUMD
reports `illegal potential model` (native runtime or Calorine `GPUNEP`, whose
error text carries GPUMD's stderr), mliport shows the detected format and the
exact converter command for the other format, using GPUMD's
`potentials/nep/nep_model_converter.py` (plain command converts legacy to
`format_version 1`; add `--reverse` to export a version-1 file to legacy NEP4).

## Configuration

```bash
.venv-nep/bin/mliport sp structure.vasp \
    --model-type nep \
    --model /path/to/nep.txt \
    --nep-runtime ase \
    --device cpu
```

```ini
MODEL_TYPE   = NEP
MODEL_PATH   = /path/to/nep.txt
NEP_RUNTIME  = gpumd          # ase | gpumd | wpe  (required)
NEP_GPUMD_COMMAND = /opt/gpumd/src/gpumd
DEVICE       = cuda:0
TASK         = bulk           # PBC semantic only; NEP has no task families
```

The same two keys reach every entry point: `--nep-runtime` / `--gpumd-command`
on the CLI, `nep_runtime=` / `nep_gpumd_command=` in the Python API,
`NEP_RUNTIME` / `NEP_GPUMD_COMMAND` in the INCAR and `settings.ini`, the
runtime selector in the TUI, and the same flags in queue task files. All of
them resolve to one normalised configuration object that reports the value
**and its source**; they cannot drift.

`MODEL_PATH` must be a single file. A directory is rejected: a folder of models
has no single identity.

## What each runtime can do

| Workflow | `NEP_RUNTIME=ase` | `NEP_RUNTIME=gpumd` |
|---|---|---|
| single point (`sp`) | yes | yes |
| fixed-cell optimisation (`opt`) | yes | yes, `minimize fire\|sd` |
| cell/box optimisation | only through the existing ASE contract | `minimize fire ... 1` |
| MD `NVE` | yes (ASE integrator) | yes (native, recommended) |
| MD `NVT` | yes (ASE integrators) | yes, thermostat-mapped (see below) |
| `NEB` / CI-NEB | yes | **rejected** |
| `batch`, `confsearch` | yes | **rejected** |

The native runtimes (`gpumd` and `wpe`) refuse `neb`, `batch` and `confsearch`
with an error that names `NEP_RUNTIME=ase`. They do not reroute them. A NEB band driven by the
native process would need its own scheduler, and quietly switching runtimes
would mix two potentials' absolute energies inside one ranking.

DFT-D3 is rejected for NEP in both runtimes. A NEP model may already carry a
van der Waals term (`nep4-vdw`), and mliport has no evidence that adding D3 on
top avoids double-counting dispersion. The option is refused, not silently
dropped.

## Precision and what "the same numbers" means

`CPUNEP` computes in float64; `GPUNEP` and native `gpumd` compute in float32.
The `precision double` option in a GPUMD input file only widens the **text**
output — it does not make the inference double precision. Comparing the two
runtimes on one structure therefore needs a measured float32 noise floor, not a
bit-for-bit expectation.

Nothing in mliport's output claims otherwise: `model.manifest.json` /
`resolved_config.json` record `numeric_precision` (`float64` or `float32`),
`per_call_subprocess`, the `gpumd` path/SHA-256/version and the actual GPU UUID.

## Cost model — do not mix these up

`NEP_RUNTIME=ase` on a CUDA device runs Calorine `GPUNEP`, which writes inputs,
launches `gpumd` and reads outputs **on every ASE evaluation**. Every MD step or
optimiser step pays process startup and file I/O. mliport warns about this at
calculator construction and records `per_call_subprocess: true`.

Native `NEP_RUNTIME=gpumd` launches one process for the entire run. Any
steps-per-second comparison between the two is a statement about the adapter,
not about NEP. Never quote a `GPUNEP` ASE-MD throughput as native GPUMD
performance.

## Native MD: thermostats, velocities, and what is not ASE

GPUMD's `ensemble nvt_*` coupling constant is `T_coup = tau_T / dt`, a
dimensionless number, and mliport converts your ASE-style time parameters
exactly:

| mliport `THERMOSTAT` | GPUMD ensemble | `tau_T` used |
|---|---|---|
| `LANGEVIN` | `nvt_lan` | `1 / friction` (friction in 1/fs) |
| `BUSSI` | `nvt_bdp` | `bussi_tau` (fs) |
| `NHC` | `nvt_nhc` | `nhc_tdamp` (fs) |

`T_coup = round(tau_T / dt)` and must be `>= 1`; anything smaller is rejected
because GPUMD would silently reinterpret it. The chosen mapping, `tau_T` and
`T_coup` are recorded in the run manifest.

`velocity <T> seed <N>` is **not** a Maxwell–Boltzmann draw and it zeroes the
total linear *and* angular momentum. Do not treat a GPUMD-initialised NVT run as
equivalent to an ASE-Maxwell initialised one; the manifest records the method
and the seed so the difference stays traceable.

Velocities written into `model.xyz` are in Å/fs. ASE `momenta` are in
amu·Å/(ASE internal time unit), so the conversion is
`momentum / mass * ase.units.fs`; a literal `p/m` would be off by ~10x.

## Native output layout

```
<out>/native/model.xyz       extended XYZ: species, positions, lattice, pbc, velocities
<out>/native/run.in         the exact input file that was executed
<out>/native/thermo.out     raw GPUMD thermo (append semantics preserved)
<out>/native/traj.xyz       raw dump_xyz output, untouched
<out>/native/stdout.log
<out>/native/stderr.log
<out>/native/restart.xyz    only when dump_restart was requested
<out>/native/provenance.json
<out>/trajectory.extxyz     normalised frames (step, time, cell, pbc, unwrapped)
<out>/manifest.json         terminal status + identity + verified frame schedule
```

Raw GPUMD files are written before any normalisation and never deleted, on
success or failure. A `gpumd` exit status of 0 with a missing or unparseable
required output is reported as `failed`, never `completed`.

### When is an MD run `completed`?

Exit status 0 only says that the process ended. An MD run is `completed` only
if its dump is the complete product of the `run.in` that was executed:

- the number of frames equals `steps // dump_interval` (GPUMD writes one frame
  per `dump_interval` completed steps, so a request that is not a multiple of
  the interval ends with a partial interval that writes no frame; 20 steps at
  interval 10 gave 2 frames and 200 at 20 gave 10 on a V100);
- every frame carries a recorded `Time=` (never inferred), the times are
  strictly increasing and uniformly spaced by `dump_interval * dt`, sit on the
  integration-step grid, and the last frame lies inside the final dump interval
  of the requested run;
- every frame has the input species in the input order, full 3-D PBC, the input
  cell (the native NVE/NVT ensembles are fixed-cell) and the same columns as
  frame 0;
- `thermo.out` has exactly one row per frame and, when its header states them,
  the same `dump_thermo`, `dt_output` and `num_atoms` as `run.in`/the input.

A run that fails any of these is `failed` with the reason in the manifest and in
the result. The normalised `trajectory.extxyz` is written to a `.partial` file
and published only after every check passed, so a failed run never leaves
something that looks like a result; the raw `native/` files stay as evidence.
The manifest also records the verified schedule (`trajectory.schedule`: frame
count, first/last step and time, interval, position convention) and the
trajectory's SHA-256.

The offset of the *first* frame inside its dump interval is a GPUMD detail that
is not asserted here; count, spacing and coverage of the requested window fix
the run length without it. The steps after the last dump of a request that is
not a multiple of the interval leave no output, so for them the exit status is
the only evidence.

The conversion is a single streaming pass (one frame in memory), so the
post-processing cost of a long run is bounded by the frame size, not the run
length.

### Loading a native run for analysis

`TrajectoryDataset.load(<out>)` (and therefore every `mliport analyze`
task) accepts a native GPUMD run directory. The manifest is authoritative: the
run must be an MD run with status `completed`, `trajectory.extxyz` must be
byte-identical to the SHA-256 the runner recorded, and the frames must agree
with the manifest (count, atoms, PBC, position convention, recorded times and
steps). Otherwise the loader raises `InvalidTrajectoryError` instead of
producing a dataset. The dataset carries the GPUMD-recorded time axis and steps,
the dump interval and `dt`, 3-D PBC, GPUMD's own per-atom masses, the target
temperature from `run.in`, and the position convention actually dumped
(`unwrapped` with `unwrapped_position`, otherwise `wrapped`). Explicit
`positions_convention`, `md_timestep_fs`, `frame_stride_steps` or
`frame_interval_fs` that contradict the manifest are refused. The native dump
holds no velocities (`dump_xyz` is run without `vel`), so VACF-type analyses are
unavailable for it.

### Units and signs

GPUMD writes `virial` (eV, nine row-major components) and a `stress` field that
is `virial / volume` in eV/Å³. ASE's stress convention is the opposite sign:

```text
ase_stress_voigt = -gpumd_stress_voigt        # xx yy zz yz xz xy, eV/Å³
GPa              = -ase_stress * 160.2176634
```

`thermo.out` columns are `T KE PE sxx syy szz syz sxz sxy ax..cz`, with the
stress components in **GPa**. Note the difference between the two files: the
`dump_xyz` `virial`/`stress` fields are the **potential** (virial) part only,
while `thermo.out` `sxx..sxy` is the **total** stress including the kinetic
contribution, so the two do not agree at finite temperature even after unit
conversion. mliport reports the potential-only stress (the quantity that is the
derivative of the potential energy, and the one comparable with the ASE
calculators of the other backends) and keeps `thermo.out` raw for inspection.

Both conventions are checked by a finite-difference known-answer test against
`CPUNEP`, not by trusting the header.

### Unwrapped positions and transport analysis

`dump_xyz ... unwrapped_position` gives the unfolded trajectory, which is what
tracer MSD, collective charge displacement and Haven ratios need. When that
column is unavailable, the manifest sets `msd_eligible: false` with a reason and
mliport refuses to derive bulk transport from sparse wrapped positions. Variable
cell runs have no single displacement reference and are not used for transport
in this release.

`restart.xyz` is an overwrite-only file with no RNG state; a single existing
file is not a reproducible MD checkpoint, and it is recorded as such.

## Versioned GPUMD model files (including NEP89)

New GPUMD models can use an element list on the first line followed by
`format_version 1` and `model nep` instead of the legacy `nep4` token:

```text
nep 2 Li S
format_version 1
model nep
zbl 1 2
cutoff 6 5 274 158
```

Both NEP runtimes now recognize this format and keep the declared element
order, model family, format version, ZBL, energy references and per-element
cutoffs in their scientific identity. Native provenance also retains the
original model's SHA-256. Only the **standard energy model** (`model nep`)
is accepted: spin/temperature, qNEP, dipole, polarizability and learned-vdW
variants are intentionally rejected. The parser validates metadata but does
**not** verify the complete parameter block. You still need a GPUMD binary
that understands the file version. Calorine support for this newer model
layout has not been verified; use the native runtime for its first real test.

## Known limits of this release

- No `qNEP` / `TNEP` / `nep4-vdw` support: those model types change the meaning
  of the energy (free energy, dipoles) and must not be used as a plain
  potential. They are outside this release's verified scope.
- Partial PBC (`T T F`) is rejected for the native runtime instead of being
  promoted to `T T T`.
- Variable-cell optimisation is exposed only through the ASE runtime contract.
- Native checkpoint/restart equivalence is not claimed.
- Accuracy of any particular `nep.txt` for a particular material is a model
  question, not a mliport question. `runtime_supported` is not
  `physically_validated_on_target`.

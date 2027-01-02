# SevenNet

SevenNet is a neural-network interatomic potential trained on large materials
datasets. mliport loads checkpoints through `sevenn==0.13.0` and records the
exact task (modal), dtype and device.

## Install

<!-- BEGIN GENERATED: environment -->
| Environment | Python | Runtime stack |
|---|---|---|
| `.venv` | 3.11, 3.12, 3.13 | `sevenn==0.13.0` (torch 2.13.0) |

```bash
./scripts/install_mliport.sh --engines sevennet --device auto
```
<!-- END GENERATED -->

SevenNet shares `.venv` with UMA. Installing either engine installs mliport
and its own package into the same environment; the installer's shared
constraints keep the pins consistent.

## Pinned profiles

<!-- BEGIN GENERATED: profiles -->
| Profile | Identity | dtype | task | head | model SHA-256 |
|---|---|---|---|---|---|
<!-- END GENERATED -->

## Optional cuEquivariance acceleration

`ACCELERATOR = cueq` (`--accelerator cueq`) sets live `enable_cueq=True` for
SevenNet. cuEquivariance is not installed by default; the missing-package
message prints the exact `uv pip install` command using the environment's
`mliport-constraints.txt` (`cuequivariance==0.6.1`, `cuequivariance-torch==0.6.1`,
`cuequivariance-ops-torch-cu12==0.6.1`; Python 3.13 has no ops wheel). On CUDA
the ops library must import; mliport fails closed instead of using the slow
generic fallback.

## Models and tasks

- Single-task checkpoints (for example `checkpoint_7net_nano_5.5.pth`) use no
  `HEAD`. Passing `HEAD` to a single-task checkpoint is an error because
  upstream silently ignores it.
- Multi-task checkpoints (`checkpoint_sevennet_omni.pth`) require an explicit
  `HEAD`/`--head`, which maps to the upstream `modal` argument. Available tasks
  are read from the checkpoint (`config["_modal_map"]`, with
  `torch.load(weights_only=True)`): `mpa`, `omat24`, `matpes_pbe`,
  `matpes_r2scan`, `mp_r2scan`, `oc20`, `oc22`, `odac23`, `omol25_low`,
  `omol25_high`, `spice`, `qcml`, `pet_mad`. A missing `HEAD` lists them.
- Energies from different tasks are not comparable; choose the task whose
  training data match the calculation. Upstream recommends `mpa` for PBE-level
  work and `matpes_r2scan` for r²SCAN.
- The checkpoint path is always resolved to a local file before loading; a
  model keyword such as `7net-omni` is never passed to the library, so mliport
  never downloads weights.

## Inference and dispersion

- Dtype is float32, recorded as the effective dtype.
- `TASK` is the PBC hint (`bulk` or `molecule`), not an upstream task family.
- Stress is available, so NPT and cell optimisation are allowed.
- `--d3` for multi-task checkpoints is accepted only when the chosen task has
  a verified dispersion-free reference functional:
  `mpa`/`omat24`/`matpes_pbe`/`oc22` with `pbe`, `oc20` with `rpbe`,
  `pet_mad` with `pbesol`, and `matpes_r2scan`/`mp_r2scan` with `r2scan`.
  A different `d3_xc` is refused. `odac23`, `omol25_low`, `omol25_high`,
  `spice` and `qcml` are refused because dispersion is included or unverified.
  Single-task checkpoints follow the existing MACE rule.

## Run it

```bash
.venv/bin/mliport sp structure.cif --model /path/to/checkpoint_sevennet_omni.pth \
  --model-type sevennet --head mpa --device cuda:0
```

```ini
MODEL_TYPE = SEVENNET
MODEL_PATH = /path/to/checkpoint_sevennet_omni.pth
TASK = bulk
# HEAD = mpa
```

## Licence

- **Upstream code:** `sevenn` is MIT-licensed (repository `LICENSE`, read
  2027-01-01).
- **Model weights:** distributed by the upstream SevenNet releases; no separate
  weights licence is stated beyond the repository MIT licence as read on
  2027-01-01.

mliport is MIT-licensed. The upstream software and model must be cited
separately; see [Citations](../citations.md).

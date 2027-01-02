# HyFF

HyFF v1.5 is a family of neural-network force fields from Tencent Hunyuan for
materials and molecules. mliport exposes the four materials models:

| Model | Release | Notes |
|---|---|---|
| `mat-flash` | `hyff-v0.2.0` | fast materials model (11.9 MB) |
| `mat-pro` | `hyff-v0.2.0` | accurate materials model (97.5 MB) |
| `mat-flash-omat` | `hyff-v0.2.0` | OMat24-pretrained materials model |
| `mat-pro-omat` | `hyff-v0.2.0` | OMat24-pretrained materials model |

Molecular models (`mol-flash`, `mol-pro`, `presto`–`largo`) are refused. The
family is identified from the checkpoint's architecture JSON, never from the
file name, so a fine-tuned checkpoint from a supported materials model stays
accepted.

## Install

<!-- BEGIN GENERATED: environment -->
| Environment | Python | Runtime stack |
|---|---|---|
| `.venv-mace` | 3.11, 3.12, 3.13 | `hyff @ git+https://github.com/Tencent-Hunyuan/Hyra-results.git@30df54464935dd02e90e17560634560b58b04285#subdirectory=AI4Science/hyff` (torch 2.8.0) |

```bash
./scripts/install_mliport.sh --engines hyff --device auto
```
<!-- END GENERATED -->

HyFF shares `.venv-mace` with MACE (torch 2.8.0 pins agree; the installer
validates the shared environment at import). Its install step is a Git
dependency and goes through the installer's GitHub check.

## Downloading weights and MODEL_PATH

Weights are not shipped in the package. The upstream package can fetch both a
`.safetensors` weights file and its sibling architecture `.json`:

```bash
.venv-mace/bin/hyff download mat-flash
.venv-mace/bin/hyff download mat-pro
.venv-mace/bin/hyff download mat-flash-omat
.venv-mace/bin/hyff download mat-pro-omat
```

Then copy both files into the repository's `models/hyff/` directory as
`models/hyff/<model>.safetensors` and `models/hyff/<model>.json`. Use distinct
names: the upstream cache names every default file `weights.safetensors`, and
those identical names would collide in the `models/` lookup.

`MODEL_PATH` must be the `.safetensors` file; the JSON with the same stem must
exist beside it. mliport hashes both files and records both in the model
identity, and never lets HyFF download weights from a model keyword.

## Pinned profiles

<!-- BEGIN GENERATED: profiles -->
| Profile | Identity | dtype | task | head | model SHA-256 |
|---|---|---|---|---|---|
<!-- END GENERATED -->

## Inference

- `HYFF_ENGINE = eager` (default): native PyTorch FP32 on CPU or GPU.
- `HYFF_ENGINE = fast`: CUDA only, always run with `precision="fp32"`;
  `fp16` and `tf32x3` are not exposed. The first call runs a parity gate on the
  run's own structure against the eager model (|ΔE| ≤ 1e-6 eV/atom,
  max|ΔF| ≤ 1e-4 eV/Å) and refuses the run on failure. Upstream's fast engine
  can silently fall back to eager after large cell changes, so `fast` is
  refused for NPT and cell optimisation. `batch` always uses `eager`.
- HyFF is a neutral singlet: the calculator is created with `charge=0,
  multiplicity=1`. A structure whose `charge` is not zero or whose
  `multiplicity`/`spin` is not 1 is refused; another model convention's `spin`
  value is never passed to HyFF, which reads `spin` as multiplicity.
- `--d3` is accepted only with `d3_xc=pbe`.
- Status: upstream states its results were recorded on NVIDIA H20 GPUs and
  "Other GPUs are untested". mliport's round-2 acceptance passes on a Tesla
  V100-SXM2-16GB for all four materials models (`eager` and `fast`, plus
  single-point, 10-step NVE, five-image NEB, 10-step NPT and CPU/GPU parity);
  other non-H20 GPUs stay unverified.

## Run it

```bash
.venv-mace/bin/mliport sp structure.cif \
  --model models/hyff/mat-flash.safetensors --model-type hyff --device cuda:0
```

```ini
MODEL_TYPE = HYFF
MODEL_PATH = models/hyff/mat-flash.safetensors
TASK = bulk
# HYFF_ENGINE = eager  # eager | fast (CUDA only)
```

## Licence

- **Upstream code:** `hyff` is Apache-2.0 (from `AI4Science/hyff/pyproject.toml`
  and the repository licence, read 2027-01-01).
- **Model weights:** the `hyff-v0.2.0` release assets follow the repository
  licence notice (Apache-2.0; read 2027-01-01).

mliport is MIT-licensed. The upstream software and model must be cited
separately; see [Citations](../citations.md).

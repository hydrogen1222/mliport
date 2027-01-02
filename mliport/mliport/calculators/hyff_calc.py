# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Modified for the mliport project: HyFF engine wrapper.

"""HyFF (hyff) engine wrapper.

Wraps ``hyff.calculator.HyFFCalculator`` behind the ``BaseMLIPCalculator``
contract. It always passes both checkpoint files explicitly (`.safetensors`
plus sibling `.json`) so HyFF never downloads weights.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

from mliport.base_calculator import BaseMLIPCalculator

if TYPE_CHECKING:
    from typing import Any

    from ase.calculators.calculator import Calculator


_HYFF_FLASH_MODEL_IDS = frozenset(
    {
        "hyff-v15-flash",
        "hyff.models.gen2_r161:build_model",
    }
)
_HYFF_PRO_MODEL_IDS = frozenset(
    {
        "hyff-v15-pro",
        "hyff-next-v2-unified",
        "hyff.models.c160_unified:build_model",
    }
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hyff_checkpoint_config(
    model_path: str | Path,
) -> tuple[Path, Path, dict[str, Any], str]:
    """Validate an explicit HyFF checkpoint and identify its model family.

    Returns ``(weights_path, json_path, config, family)`` where family is
    ``"mat-flash"`` or ``"mat-pro"``. Molecular and other-family checkpoints
    are refused from the architecture JSON, never from the file name.
    """
    weights = Path(model_path)
    if not weights.is_file():
        raise FileNotFoundError(f"HyFF model file not found: {weights}")
    if weights.suffix.lower() != ".safetensors":
        raise ValueError(
            "HyFF MODEL_PATH must be a .safetensors checkpoint file "
            f"(got {weights.suffix!r}); the sibling .json architecture file "
            "must exist."
        )
    config_path = weights.with_suffix(".json")
    if not config_path.is_file():
        raise FileNotFoundError(
            "HyFF MODEL_PATH needs its sibling architecture JSON: "
            f"{config_path} was not found"
        )
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Cannot read HyFF architecture JSON {config_path.name}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError("HyFF architecture JSON must be an object")
    model_id = data.get("model_id")
    model_config = data.get("model_config")
    if not isinstance(model_id, str) or not isinstance(model_config, dict):
        raise ValueError("HyFF architecture JSON needs model_id and model_config")
    if model_id in _HYFF_PRO_MODEL_IDS:
        # mol-pro carries long-range charge equilibration/dipoles and
        # dispersion; mat-pro carries the periodic Ewald/short-range terms.
        if (
            "long_range_mode" in model_config
            or bool(model_config.get("use_dispersion"))
            or bool(model_config.get("use_dipoles"))
        ):
            raise ValueError(
                "HyFF checkpoint is a molecular model (+mol-pro family); "
                "mliport's HyFF scope is the materials models mat-flash, "
                "mat-pro, mat-flash-omat and mat-pro-omat."
            )
        family = "mat-pro"
    elif model_id in _HYFF_FLASH_MODEL_IDS:
        max_z = model_config.get("max_z")
        if (
            "switch" not in model_config
            or bool(model_config.get("use_dipoles"))
            or (isinstance(max_z, int) and max_z > 94)
        ):
            raise ValueError(
                "HyFF checkpoint is a molecular model (+mol-flash family); "
                "mliport's HyFF scope is the materials models mat-flash, "
                "mat-pro, mat-flash-omat and mat-pro-omat."
            )
        family = "mat-flash"
    else:
        raise ValueError(
            f"HyFF checkpoint model_id {model_id!r} is outside the supported "
            "materials scope (mat-flash, mat-pro, mat-flash-omat, mat-pro-omat)."
        )
    return weights, config_path, data, family


class HyFFCalculatorWrapper(BaseMLIPCalculator):
    """Wrapper for HyFF calculations."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cpu",
        task: str = "bulk",
        hyff_engine: str = "eager",
    ):
        self.model_path = Path(model_path)
        self._device = device
        self._task = str(task).strip().lower()
        self._hyff_engine = str(hyff_engine).strip().lower()
        self._calculator: Calculator | None = None
        self._eager_calculator: Calculator | None = None
        self._fast_parity: dict[str, Any] | None = None
        if self._task not in {"bulk", "molecule"}:
            raise ValueError("HyFF task must be 'bulk' or 'molecule'.")
        dev = str(device).strip().lower()
        if dev not in {"cpu", "cuda", "gpu"} and not (
            dev.startswith("cuda:") and dev[5:].isdigit()
        ):
            raise ValueError(
                f"Invalid HyFF device {device!r}. Use cpu, cuda, gpu, or cuda:N."
            )
        if self._hyff_engine not in {"eager", "fast"}:
            raise ValueError(
                f"Invalid HYFF_ENGINE {hyff_engine!r}; choose 'eager' or 'fast'."
            )
        if self._hyff_engine == "fast" and dev == "cpu":
            raise ValueError(
                "HYFF_ENGINE=fast needs a CUDA device; use HYFF_ENGINE=eager on cpu."
            )
        weights, config_path, config, family = hyff_checkpoint_config(self.model_path)
        self.model_path = weights
        self._config_path = config_path
        self._config = config
        self._family = family
        self._weights_sha256 = _file_sha256(weights)
        self._json_sha256 = _file_sha256(config_path)

    @property
    def _normalized_device(self) -> str:
        dev = str(self._device).strip().lower()
        return "cuda" if dev == "gpu" else dev

    @staticmethod
    def _neutralize_atoms(atoms) -> None:
        if atoms is None:
            return
        info = getattr(atoms, "info", {})
        charge = info.get("charge")
        if charge not in (None, 0, 0.0):
            raise ValueError(
                "HyFF is a neutral singlet only: non-neutral charge "
                f"{charge!r} is refused."
            )
        multiplicity = info.get("multiplicity")
        spin = info.get("spin")
        if (
            multiplicity is not None
            and spin is not None
            and float(multiplicity) != float(spin)
        ):
            raise ValueError(
                'atoms.info has different "multiplicity" and "spin"; HyFF '
                "expects multiplicity 2S+1 only."
            )
        effective = multiplicity if multiplicity is not None else spin
        if effective not in (None, 1, 1.0):
            raise ValueError(
                "HyFF is a neutral singlet only: non-singlet multiplicity "
                f"{effective!r} is refused."
            )
        # Never pass another model convention's spin value to HyFF, which
        # reads atoms.info["spin"] as multiplicity.
        info.pop("spin", None)
        info["charge"] = 0
        info["multiplicity"] = 1

    def _guard_atoms(self, calculator) -> None:
        original = calculator.calculate

        def checked(atoms=None, properties=None, system_changes=None):
            from ase.calculators.calculator import all_changes  # noqa: PLC0415

            target = atoms if atoms is not None else getattr(calculator, "atoms", None)
            self._neutralize_atoms(target)
            return original(
                target,
                properties=["energy"] if properties is None else properties,
                system_changes=all_changes
                if system_changes is None
                else system_changes,
            )

        calculator.calculate = checked

    def _make_calculator(self, engine: str):
        from hyff.calculator import HyFFCalculator  # noqa: PLC0415

        kwargs: dict[str, Any] = {
            "weights": str(self.model_path.resolve()),
            "device": self._normalized_device,
            "engine": engine,
            "charge": 0,
            "multiplicity": 1,
        }
        if engine == "fast":
            kwargs["precision"] = "fp32"
        return HyFFCalculator(**kwargs)

    def _apply_device_env(self) -> None:
        from mliport.devices import require_isolated_visibility  # noqa: PLC0415

        require_isolated_visibility(self._device, "HyFF")

    def get_calculator(self) -> Calculator:
        if self._calculator is None:
            self._apply_device_env()
            if self._hyff_engine == "eager":
                calculator = self._make_calculator("eager")
                self._guard_atoms(calculator)
                self._calculator = calculator
            else:
                eager = self._make_calculator("eager")
                fast = self._make_calculator("fast")
                self._eager_calculator = eager
                self._install_fast_gate(fast, eager)
                self._calculator = fast
        return self._calculator

    def _install_fast_gate(self, fast, eager) -> None:
        from ase.calculators.calculator import all_changes  # noqa: PLC0415

        original_fast = fast.calculate
        original_eager = eager.calculate
        state = {"checked": False}

        def gated(atoms=None, properties=None, system_changes=None):
            target = atoms if atoms is not None else getattr(fast, "atoms", None)
            self._neutralize_atoms(target)
            if not state["checked"]:
                if target is None:
                    raise RuntimeError(
                        "HYFF_ENGINE=fast needs the run's structure for the "
                        "first-call parity gate."
                    )
                eager_atoms = target.copy()
                fast_atoms = target.copy()
                original_eager(eager_atoms, ["energy", "forces"], all_changes)
                original_fast(fast_atoms, ["energy", "forces"], all_changes)
                parity = self._parity(eager.results, fast.results, len(target))
                if not parity["passed"]:
                    raise RuntimeError(
                        "HyFF fast-engine parity check failed against eager: "
                        f"|dE|={parity['energy_delta_eV_per_atom']:.3e} eV/atom "
                        f"(limit 1.0e-06), max|dF|="
                        f"{parity['max_force_delta_eV_per_A']:.3e} eV/A "
                        "(limit 1.0e-04). Refusing the run."
                    )
                self._fast_parity = parity
                state["checked"] = True
            return original_fast(
                target,
                properties=["energy"] if properties is None else properties,
                system_changes=all_changes
                if system_changes is None
                else system_changes,
            )

        fast.calculate = gated

    @staticmethod
    def _parity(eager_results, fast_results, n_atoms) -> dict[str, Any]:
        import numpy as np  # noqa: PLC0415

        delta_e = abs(
            float(fast_results["energy"]) - float(eager_results["energy"])
        ) / max(1, n_atoms)
        eager_f = np.asarray(eager_results["forces"], dtype=float)
        fast_f = np.asarray(fast_results["forces"], dtype=float)
        delta_f = float(np.max(np.abs(fast_f - eager_f))) if eager_f.size else 0.0
        return {
            "energy_delta_eV_per_atom": delta_e,
            "max_force_delta_eV_per_A": delta_f,
            "threshold_energy_eV_per_atom": 1.0e-6,
            "threshold_force_eV_per_A": 1.0e-4,
            "passed": bool(delta_e <= 1.0e-6 and delta_f <= 1.0e-4),
        }

    @property
    def task(self) -> str:
        return self._task

    @property
    def has_stress(self) -> bool:
        return "stress" in self.implemented_properties

    def info(self) -> dict:
        self.get_calculator()
        dev = self._normalized_device
        actual_type = "cpu" if dev == "cpu" else "cuda"
        logical_index = (
            int(dev.split(":", 1)[1])
            if dev.startswith("cuda:")
            else 0
            if actual_type == "cuda"
            else None
        )
        actual_uuid = None
        if actual_type == "cuda":
            try:
                import torch  # noqa: PLC0415

                from mliport.devices import (  # noqa: PLC0415
                    _isolated_visibility_uuid,
                    _torch_device_uuid,
                )

                actual_uuid = _torch_device_uuid(torch, logical_index)
                if actual_uuid is None:
                    actual_uuid = _isolated_visibility_uuid(0)
            except Exception:  # noqa: BLE001 - report None, never invent a UUID
                from mliport.devices import _isolated_visibility_uuid  # noqa: PLC0415

                actual_uuid = _isolated_visibility_uuid(0)
        return {
            "model_type": "hyff",
            "model_path": str(self.model_path),
            "device": self._device,
            "requested_device": self._device,
            "actual_device_type": actual_type,
            "actual_device_logical_index": logical_index,
            "actual_device_uuid": actual_uuid,
            "actual_device": dev,
            "task": self._task,
            "hyff_engine": self._hyff_engine,
            "hyff_model_family": self._family,
            "hyff_model_id": self._config.get("model_id"),
            "hyff_json_path": str(self._config_path),
            "hyff_json_sha256": self._json_sha256,
            "weights_sha256": self._weights_sha256,
            "model_precision": ["float32"],
            "dtype_effective": "float32",
            "charge_spin": [0, 1],
            "charge_spin_policy": "neutral singlet (charge=0, multiplicity=1)",
            "hyff_fast_parity": self._fast_parity,
            "compile_enabled": self._hyff_engine == "fast",
            "implemented_properties": self.implemented_properties,
            "has_stress": self.has_stress,
        }

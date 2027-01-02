# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Modified for the mliport project: SevenNet engine wrapper.

"""SevenNet (sevenn) engine wrapper.

Wraps ``sevenn.calculator.SevenNetCalculator`` behind the
``BaseMLIPCalculator`` contract. ``sevenn`` is imported lazily.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from mliport.base_calculator import BaseMLIPCalculator

if TYPE_CHECKING:
    from typing import Any

    from ase.calculators.calculator import Calculator


def sevennet_checkpoint_modal_map(model_path: str | Path) -> dict[str, Any]:
    """Read the ``_modal_map`` from a SevenNet checkpoint with weights_only."""
    import torch  # noqa: PLC0415

    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        return {}
    config = payload.get("config")
    if not isinstance(config, dict):
        return {}
    modal_map = config.get("_modal_map")
    if isinstance(modal_map, dict):
        return {str(key): value for key, value in modal_map.items()}
    return {}


class SevenNetCalculatorWrapper(BaseMLIPCalculator):
    """Wrapper for SevenNet calculations."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cpu",
        task: str = "bulk",
        head: str | None = None,
        accelerator: str = "none",
    ):
        self.model_path = Path(model_path)
        self._device = device
        self._task = str(task).strip().lower()
        self._head = str(head).strip() if head is not None else None
        self._accelerator = str(accelerator).strip().lower()
        self._active_head: str | None = None
        self._available_tasks: list[str] = []
        self._model_precision: list[str] = ["float32"]
        self._calculator: Calculator | None = None

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        if not self.model_path.is_file():
            raise ValueError(
                f"SevenNet model_path must be a checkpoint file, got: {self.model_path}"
            )
        if self._task not in {"bulk", "molecule"}:
            raise ValueError("SevenNet task must be 'bulk' or 'molecule'.")
        dev = str(device).lower()
        if dev not in {"cpu", "cuda", "gpu"} and not (
            dev.startswith("cuda:") and dev[5:].isdigit()
        ):
            raise ValueError(
                f"Invalid SevenNet device {device!r}. Use cpu, cuda, gpu, or cuda:N."
            )
        if head is not None and not self._head:
            raise ValueError("SevenNet head (modal) must be a non-empty name.")
        if self._accelerator not in {"none", "cueq"}:
            raise ValueError(
                f"Invalid ACCELERATOR {accelerator!r}; choose 'none' or 'cueq'."
            )

    def _resolve_modal(self) -> str | None:
        """Validate HEAD against the checkpoint's task list and map it to modal."""
        try:
            modal_map = sevennet_checkpoint_modal_map(self.model_path)
        except Exception as exc:  # noqa: BLE001 - fail closed on unreadable config
            raise RuntimeError(
                "Cannot inspect SevenNet checkpoint task list with "
                f"torch.load(weights_only=True): {type(exc).__name__}: {exc}"
            ) from exc
        self._available_tasks = list(modal_map)
        if self._available_tasks:
            if self._head is None:
                raise ValueError(
                    "This SevenNet checkpoint is multi-task, so HEAD/modal is "
                    "required. Available tasks: " + ", ".join(self._available_tasks)
                )
            matches = [
                task
                for task in self._available_tasks
                if task.lower() == self._head.lower()
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"SevenNet head/modal {self._head!r} is not present in this "
                    "checkpoint. Available tasks: " + ", ".join(self._available_tasks)
                )
            self._active_head = matches[0]
            return self._active_head
        if self._head is not None:
            raise ValueError(
                "This SevenNet checkpoint is single-task; upstream silently "
                f"ignores HEAD/modal {self._head!r}. Remove HEAD/--head."
            )
        self._active_head = None
        return None

    def get_calculator(self) -> Calculator:
        """Return the cached SevenNet ASE calculator (lazy import)."""
        if self._calculator is None:
            modal = self._resolve_modal()
            if self._accelerator == "cueq":
                from mliport.calculators.cueq import require_cueq  # noqa: PLC0415

                require_cueq(self._device)
            try:
                from sevenn.calculator import SevenNetCalculator  # noqa: PLC0415
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "SevenNet support requires the 'sevenn' package "
                    "(sevenn==0.13.0). Install it in .venv with "
                    "./scripts/install_mliport.sh --engines sevennet"
                ) from exc
            dev = str(self._device).strip().lower()
            if dev == "gpu":
                dev = "cuda"
            # A resolved path is mandatory: a bare keyword would trigger an
            # upstream network download.
            kwargs: dict[str, Any] = {
                "model": str(self.model_path.resolve()),
                "file_type": "checkpoint",
                "device": dev,
                "enable_cueq": self._accelerator == "cueq",
            }
            if modal is not None:
                kwargs["modal"] = modal
            calculator = SevenNetCalculator(**kwargs)
            model = getattr(calculator, "model", None)
            parameters = getattr(model, "parameters", None)
            if callable(parameters):
                try:
                    dtypes = sorted(
                        {
                            str(parameter.dtype).removeprefix("torch.")
                            for parameter in parameters()
                            if getattr(parameter, "is_floating_point", lambda: False)()
                        }
                    )
                    if dtypes:
                        self._model_precision = dtypes
                except Exception:  # noqa: BLE001 - best effort metadata
                    pass
            self._calculator = calculator
        return self._calculator

    @property
    def task(self) -> str:
        return self._task

    @property
    def has_stress(self) -> bool:
        return "stress" in self.implemented_properties

    def info(self) -> dict:
        from mliport.devices import torch_model_identity  # noqa: PLC0415

        self.get_calculator()
        model = getattr(self._calculator, "model", None)
        identity = torch_model_identity(model, self._device)
        return {
            **identity,
            "model_type": "sevennet",
            "model_path": str(self.model_path),
            "device": self._device,
            "task": self._task,
            "head": self._head,
            "requested_head": self._head,
            "active_head": self._active_head,
            "modal": self._active_head,
            "available_heads": list(self._available_tasks),
            "available_tasks": list(self._available_tasks),
            "model_precision": self._model_precision,
            "dtype_effective": "float32",
            "accelerator": self._accelerator,
            "cutoff": getattr(self._calculator, "cutoff", None),
            "implemented_properties": self.implemented_properties,
            "has_stress": self.has_stress,
        }

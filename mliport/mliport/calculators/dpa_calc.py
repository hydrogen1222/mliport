# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Modified for the mliport project: DPA (DeepMD-kit) engine wrapper.

"""
DPA (DeepMD-kit) engine wrapper.

Wraps ``deepmd.calculator.DP`` behind the ``BaseMLIPCalculator`` contract.
``deepmd-kit`` is imported lazily so mliport works without it installed; users
only need it when selecting ``--model-type dpa``.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from mliport.base_calculator import BaseMLIPCalculator

if TYPE_CHECKING:
    from ase.calculators.calculator import Calculator


def tensor_load_verdict(name: str, source, loaded) -> str | None:
    """Compare one checkpoint tensor with the tensor the runtime constructed.

    Returns ``None`` when they are identical, the migration note when the
    runtime only widened the dtype losslessly, and raises ``RuntimeError`` for
    anything else.

    Only *safe* widening (for example float32 -> float64) is accepted, because
    it cannot change a stored value. Narrowing, shape changes and value changes
    are refused: they mean the runtime is not loading the checkpoint that was
    written, and the resulting numbers would silently belong to a different
    model.
    """
    import torch  # noqa: PLC0415

    if source.shape != loaded.shape:
        raise RuntimeError(
            f"DPA checkpoint tensor changed shape during loading: {name} "
            f"{tuple(source.shape)} -> {tuple(loaded.shape)}. Use the upstream "
            "implementation that produced this checkpoint."
        )
    if source.dtype == loaded.dtype:
        if not torch.equal(source, loaded):
            raise RuntimeError(
                f"DPA checkpoint tensor changed during loading: {name}; "
                "refusing changed values, shapes or dtype."
            )
        return None
    # Only a strictly wider floating type is a lossless load. torch.can_cast
    # also allows float64 -> float32, which would drop precision, so the width
    # order is spelled out here instead of delegated.
    widths = {
        torch.float16: 1,
        torch.bfloat16: 1,
        torch.float32: 2,
        torch.float64: 3,
    }
    wider = (
        source.dtype in widths
        and loaded.dtype in widths
        and widths[loaded.dtype] > widths[source.dtype]
        and torch.equal(source.to(loaded.dtype), loaded)
    )
    if not wider:
        raise RuntimeError(
            f"DPA checkpoint tensor changed dtype during loading: {name} "
            f"{source.dtype} -> {loaded.dtype}; only a lossless widening with "
            "identical values is accepted."
        )
    return f"upstream loaded {name} as {str(source.dtype).removeprefix('torch.')}->{str(loaded.dtype).removeprefix('torch.')}"


#: Accepted values of ``DPA_RUNTIME``. ``current`` is the pinned DPA-4-capable
#: deepmd-kit in ``.venv-dpa``; ``legacy`` is the pre-release DPA-2 runtime in
#: ``.venv-dpa-legacy`` that reconstructs older DPA-2 checkpoints (DPA-SSE).
DPA_RUNTIMES: tuple[str, ...] = ("current", "legacy")

#: Accepted values of ``DPA_INFERENCE``.
DPA_INFERENCE_MODES: tuple[str, ...] = ("eager", "frozen")

#: Descriptor types upstream can freeze for ASE single-point inference.
_FROZEN_DESCRIPTOR_TYPES = frozenset({"dpa4", "dpa4c"})

#: Parity thresholds for the first export (eV/atom, eV/Angstrom).
_FROZEN_PARITY_ENERGY_EV_PER_ATOM = 1.0e-6
_FROZEN_PARITY_FORCE_EV_PER_A = 1.0e-4

#: The one deepmd-kit release the legacy environment pins. 3.0.0b0 is too old
#: (it does not know ``use_tebd_bias``) and 3.0.0b4 already changed the
#: repformer layout, so only b3 reconstructs a DPA-SSE checkpoint unmodified.
_LEGACY_DEEPMD_RELEASE = "3.0.0b3"

#: Descriptor types the legacy runtime can reconstruct exactly. Anything else
#: (DPA-3 ``sezm``/``dpa3``, DPA4 ``dpa4``, DPA4C ``dpa4c``) belongs to the
#: current runtime.
_LEGACY_DESCRIPTOR_TYPES = frozenset({"dpa2"})


def installed_deepmd_version() -> str | None:
    """Installed ``deepmd-kit`` version, or ``None`` when it cannot be read."""
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    try:
        return version("deepmd-kit")
    except PackageNotFoundError:
        return None


def dpa_runtime_problems(runtime: str, deepmd_version: str | None) -> list[str]:
    """Why ``runtime`` cannot run in an environment with ``deepmd_version``.

    This is the whole runtime switch: mliport never falls back from one
    environment to the other, so a mismatch is an error, not a hint.
    """
    if runtime not in DPA_RUNTIMES:
        return [
            f"Unknown DPA_RUNTIME {runtime!r}; choose from {', '.join(DPA_RUNTIMES)}."
        ]
    if deepmd_version is None:
        if runtime == "legacy":
            return [
                "DPA_RUNTIME=legacy needs the DPA-2 pre-release environment "
                f"(.venv-dpa-legacy, deepmd-kit =={_LEGACY_DEEPMD_RELEASE}), but "
                "deepmd-kit is not installed here. Install it with "
                "`./scripts/install_mliport.sh --engines dpa-legacy`."
            ]
        # The current runtime reports the missing package itself, in the same
        # actionable wording the rest of mliport uses; do not pre-empt it.
        return []
    legacy_env = deepmd_version.split("+", 1)[0] == _LEGACY_DEEPMD_RELEASE
    if runtime == "legacy" and not legacy_env:
        return [
            f"DPA_RUNTIME=legacy needs the DPA-2 pre-release environment "
            f"(.venv-dpa-legacy, deepmd-kit =={_LEGACY_DEEPMD_RELEASE}), but this "
            f"environment has deepmd-kit {deepmd_version}. Only "
            f"{_LEGACY_DEEPMD_RELEASE} is verified. Install it with "
            "`./scripts/install_mliport.sh --engines dpa-legacy` and run "
            "`./bin/mliport-dpa-legacy ...`; mliport does not fall back."
        ]
    if runtime == "current" and legacy_env:
        return [
            f"This environment has the legacy deepmd-kit {deepmd_version}, "
            "which cannot load DPA-3/DPA4 checkpoints. Set DPA_RUNTIME=legacy "
            "explicitly if the checkpoint is a DPA-2 model, or run in "
            "`.venv-dpa` for the current runtime."
        ]
    return []


class DPACalculatorWrapper(BaseMLIPCalculator):
    """Wrapper for DeepMD-kit DPA ASE calculators."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cpu",
        task: str = "bulk",
        head: str | None = None,
        dpa_runtime: str = "current",
        dpa_inference: str = "eager",
    ):
        """
        Initialize DPA calculator wrapper.

        Args:
            model_path: Path to a DPA model (``.pth``/``.pt`` for PyTorch
                backend, or ``.pb`` for the legacy TensorFlow backend).
            device: Device for calculation (``cpu`` or ``cuda``).
            task: PBC hint (``bulk`` or ``molecule``); not consumed by DPA.
            head: Optional branch/head for a multi-task DeepMD model.
            dpa_runtime: ``current`` (pinned DPA-4-capable runtime, default) or
                ``legacy`` (the DPA-2 pre-release environment for checkpoints
                such as DPA-SSE). Never inferred and never switched silently.
            dpa_inference: ``eager`` (default, load the .pt directly) or
                ``frozen`` (compile and cache a .pt2 archive; DPA4, DPA4C and
                DPA-4.5 only). Never inferred and never switched silently.
        """
        self.model_path = Path(model_path)
        self._device = device
        self._task = str(task).strip().lower()
        self._head = str(head).strip() if head is not None else None
        self._dpa_runtime = str(dpa_runtime).strip().lower()
        if self._dpa_runtime not in DPA_RUNTIMES:
            raise ValueError(
                f"Invalid DPA runtime {dpa_runtime!r}. "
                f"Choose from: {', '.join(DPA_RUNTIMES)}"
            )
        self._dpa_inference = str(dpa_inference).strip().lower()
        if self._dpa_inference not in DPA_INFERENCE_MODES:
            raise ValueError(
                f"Invalid DPA inference mode {dpa_inference!r}. "
                f"Choose from: {', '.join(DPA_INFERENCE_MODES)}"
            )
        if self._dpa_runtime == "legacy" and self._dpa_inference == "frozen":
            raise ValueError(
                "DPA_INFERENCE=frozen is not supported with DPA_RUNTIME=legacy; "
                "only DPA4, DPA4C and DPA-4.5 checkpoints can be frozen."
            )
        if self.model_path.suffix.lower() == ".pt2":
            raise ValueError(
                "A user-supplied .pt2 archive cannot be verified: its head and "
                "source checkpoint are unknown. Pass the source .pt checkpoint "
                "and use DPA_INFERENCE=frozen so mliport verifies and freezes it."
            )
        if self._dpa_inference == "frozen" and self.model_path.suffix.lower() == ".pb":
            raise ValueError(
                "DPA_INFERENCE=frozen only supports PyTorch .pt checkpoints "
                "(DPA4, DPA4C, DPA-4.5); .pb legacy models cannot be frozen."
            )
        self._active_head: str | None = None
        self._available_heads: list[str] = []
        self._model_precision: list[str] = []
        self._checkpoint_tensors_verified = False
        self._checkpoint_migrations: list[str] = []
        self._charge_spin_model = False
        self._descriptor_type: str | None = None
        self._calculator: Calculator | None = None
        self._runtime_calculator: Calculator | None = None
        self._frozen_cache_key: str | None = None
        self._cached_manifest: dict = {}
        self._frozen_effective_env: dict = {}
        self._frozen_runtime_calc = None
        self._frozen_info: dict = {}

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        if self._task not in {"bulk", "molecule"}:
            raise ValueError("DPA task must be 'bulk' or 'molecule'.")
        if head is not None and not str(head).strip():
            raise ValueError("DPA head must be a non-empty branch name.")
        dev = str(device).lower()
        if dev not in {"cpu", "cuda", "gpu"} and not (
            dev.startswith("cuda:") and dev[5:].isdigit()
        ):
            raise ValueError(
                f"Invalid DPA device {device!r}. Use cpu, cuda, gpu, or cuda:N."
            )

    def get_calculator(self) -> Calculator:
        """Return the cached DPA ASE calculator (lazy import)."""
        if self._runtime_calculator is not None:
            return self._runtime_calculator
        if self._calculator is None:
            self._apply_device_env()
            if self._dpa_inference == "frozen":
                self._configure_frozen_env()
            problems = dpa_runtime_problems(
                self._dpa_runtime, installed_deepmd_version()
            )
            if problems:
                raise RuntimeError("\n".join(problems))
            if self._dpa_runtime == "legacy":
                # The legacy loader calls torch.load without weights_only on an
                # older torch. Refuse an un-converted training checkpoint here
                # instead of letting it unpickle arbitrary objects.
                self._require_safe_checkpoint()
                self._require_legacy_compatible_definition()
            if self.model_path.suffix.lower() == ".pb":
                try:
                    import tensorflow as tf  # noqa: F401, PLC0415
                except ImportError as exc:
                    raise ImportError(
                        "DPA .pb requires the dpa-tensorflow-legacy runtime. "
                        "The dpa-pytorch installer profile only certifies .pt/.pth; "
                        "install a compatible DeepMD TensorFlow environment separately."
                    ) from exc
            self._preload_packaged_cuda_runtime()
            try:
                from deepmd.calculator import DP  # noqa: PLC0415
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "DPA support requires the 'deepmd-kit' package.\n"
                    "Install with: pip install deepmd-kit>=3.0.0"
                ) from e
            kwargs = {
                "model": str(self.model_path),
                "type_dict": None,
            }
            if self._head is not None:
                kwargs["head"] = self._head
            calculator = DP(**kwargs)
            try:
                self._inspect_loaded_model(calculator)
                self._validate_pt_checkpoint(calculator)
                if (
                    self._dpa_runtime == "legacy"
                    and not self._checkpoint_tensors_verified
                ):
                    # In the legacy environment this verification is the only
                    # guard against a partial or reshaped load (spec §5.3), so a
                    # silently skipped check is a failure, not a warning.
                    raise RuntimeError(
                        "The legacy DPA runtime refuses to run without tensor "
                        "verification: the loader did not expose an inspectable "
                        "torch model, so the checkpoint could not be compared "
                        "with the network that was built. Run it with "
                        "DPA_RUNTIME=current if the current runtime supports it."
                    )
            except BaseException:
                self._active_head = None
                self._available_heads = []
                self._model_precision = []
                self._checkpoint_tensors_verified = False
                self._checkpoint_migrations = []
                self._charge_spin_model = False
                self._descriptor_type = None
                raise
            if (
                self._dpa_inference == "frozen"
                and self._descriptor_type not in _FROZEN_DESCRIPTOR_TYPES
            ):
                raise ValueError(
                    "DPA_INFERENCE=frozen supports only DPA4, DPA4C and "
                    "DPA-4.5 checkpoints; this checkpoint declares descriptor "
                    f"type {self._descriptor_type!r}. Use DPA_INFERENCE=eager."
                )
            self._guard_charge_spin(calculator)
            # Publish only after inspection succeeds. A failed load must not
            # turn a retry into access to an unvalidated task/head.
            self._calculator = calculator
            if self._dpa_inference == "eager":
                self._runtime_calculator = calculator
                self._frozen_info = {}
            else:
                self._runtime_calculator = self._resolve_frozen_runtime(calculator)
        assert self._runtime_calculator is not None
        return self._runtime_calculator

    def _require_safe_checkpoint(self) -> None:
        """Refuse a checkpoint that only loads with unsafe unpickling.

        ``SSE-VASP-dpa2.pt`` as distributed by AIS Square is a *training*
        checkpoint carrying NumPy scalars; deepmd-kit 3.0.0b3 runs on a torch
        whose ``torch.load`` defaults to ``weights_only=False``, so it would
        silently unpickle it. The legacy runtime only ever loads the
        trust-gated conversion produced by ``scripts/convert_dpa_checkpoint.py``.
        """
        if self.model_path.suffix.lower() != ".pt":
            raise ValueError(
                "The legacy DPA runtime only loads '.pt' checkpoints produced by "
                "scripts/convert_dpa_checkpoint.py; got "
                f"{self.model_path.name!r}. Convert the trusted file first, or "
                "use DPA_RUNTIME=current for a checkpoint the current runtime "
                "can read."
            )
        try:
            import torch  # noqa: PLC0415

            torch.load(self.model_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise RuntimeError(
                "Refusing to load this DPA checkpoint in the legacy runtime: it "
                "does not load with torch.load(weights_only=True), so loading it "
                "would unpickle arbitrary objects. Convert the trusted file "
                "once with scripts/convert_dpa_checkpoint.py "
                "(--i-trust-this-file) and pass the converted file instead. "
                f"Underlying error: {type(exc).__name__}: {exc}"
            ) from exc

    def _require_legacy_compatible_definition(self) -> None:
        """Refuse DPA-3/DPA4/DPA4C checkpoints in the DPA-2 legacy runtime."""
        import torch  # noqa: PLC0415

        payload = torch.load(self.model_path, map_location="cpu", weights_only=True)
        state = payload.get("model", payload) if isinstance(payload, dict) else payload
        if not isinstance(state, dict):
            raise ValueError(
                "The legacy DPA runtime cannot read this checkpoint's model "
                "definition, so it cannot verify that the network is DPA-2. "
                "Convert it with scripts/convert_dpa_checkpoint.py or run it "
                "with DPA_RUNTIME=current."
            )
        extra = state.get("_extra_state")
        definition = extra.get("model_params", {}) if isinstance(extra, dict) else {}
        descriptor = (
            definition.get("descriptor", {}) if isinstance(definition, dict) else {}
        )
        descriptor_type = (
            descriptor.get("type") if isinstance(descriptor, dict) else None
        )
        if descriptor_type in _LEGACY_DESCRIPTOR_TYPES:
            return
        raise ValueError(
            "DPA_RUNTIME=legacy can only reconstruct DPA-2 checkpoints; this "
            f"checkpoint declares descriptor type {descriptor_type!r}. Run it "
            "with the current runtime instead (`.venv-dpa`, DPA_RUNTIME=current); "
            "the legacy environment cannot represent DPA-3, DPA4 or DPA4C "
            "models."
        )

    def _inspect_loaded_model(self, calculator: Calculator) -> None:
        """Resolve the active DeepMD branch and fail closed for multi-task PESs."""
        import json  # noqa: PLC0415

        evaluator = getattr(calculator, "dp", None)
        getter = getattr(evaluator, "get_model_def_script", None)
        if not callable(getter):
            # Older single-task backends do not expose model metadata.  A
            # requested head was already validated by DP construction; with no
            # head there is no evidence that this is a multi-task model.
            self._active_head = self._head
            return
        model_def = getter()
        if isinstance(model_def, str):
            model_def = json.loads(model_def)
        self._inspect_model_definition(model_def)

    def _inspect_model_definition(self, model_def: dict) -> None:
        """Validate the full checkpoint definition, including exportable heads."""
        if not isinstance(model_def, dict):
            raise RuntimeError(
                "DeepMD returned an unreadable model definition; refusing to "
                "guess the active task/head."
            )
        branches = model_def.get("model_dict")
        if not isinstance(branches, dict) or not branches:
            self._active_head = None
            self._model_precision = _deepmd_precisions(model_def)
            self._charge_spin_model = _charge_spin_embedding(model_def)
            descriptor = model_def.get("descriptor", {})
            self._descriptor_type = (
                descriptor.get("type") if isinstance(descriptor, dict) else None
            )
            return

        self._available_heads = list(branches)
        if self._head is None:
            preview = ", ".join(self._available_heads[:12])
            suffix = " ..." if len(self._available_heads) > 12 else ""
            raise ValueError(
                "The DPA/DeepMD model is multi-task, so --head/HEAD is "
                f"required. Available canonical branches: {preview}{suffix}. "
                "Use `dp show MODEL model-branch` for canonical names and aliases."
            )

        requested = str(self._head)
        matches: list[str] = []
        for canonical, branch in branches.items():
            aliases = (
                branch.get("model_branch_alias", []) if isinstance(branch, dict) else []
            )
            if isinstance(aliases, str):
                aliases = [aliases]
            elif not isinstance(aliases, (list, tuple, set)):
                aliases = []
            if requested == canonical or requested in aliases:
                matches.append(str(canonical))
        if len(matches) != 1:
            if not matches:
                raise ValueError(
                    f"DPA head {requested!r} is not present in this model. "
                    f"Available canonical branches: {', '.join(self._available_heads)}"
                )
            raise ValueError(
                f"DPA head alias {requested!r} is ambiguous across branches: "
                f"{', '.join(matches)}"
            )
        self._active_head = matches[0]
        selected = branches[self._active_head]
        self._model_precision = _deepmd_precisions(selected)
        self._charge_spin_model = _charge_spin_embedding(selected)
        descriptor = selected.get("descriptor", {})
        self._descriptor_type = (
            descriptor.get("type") if isinstance(descriptor, dict) else None
        )

    @staticmethod
    def _torch_model(calculator):
        """Find tensors in both upstream PyTorch evaluator implementations.

        pt_expt's get_model() can return a callable eager runner; its actual
        weights live on _dpmodel. The regular pt evaluator owns a ModelWrapper.
        """
        evaluator = getattr(getattr(calculator, "dp", None), "deep_eval", None)
        model = getattr(evaluator, "_dpmodel", None)
        return model if model is not None else getattr(evaluator, "dp", None)

    def _validate_pt_checkpoint(self, calculator) -> None:
        """Reject partial loads or implicit dtype conversions before inference.

        Upstream pt 3.2 loads state_dict with strict=False. A missing learned
        tensor would otherwise retain an initialization value. Read only with
        the restricted unpickler and compare the selected head's tensor state.
        """
        if self.model_path.suffix.lower() != ".pt":
            return
        model = self._torch_model(calculator)
        if model is None:
            return
        import torch  # noqa: PLC0415

        if not isinstance(model, torch.nn.Module):
            return
        payload = torch.load(self.model_path, map_location="cpu", weights_only=True)
        state = payload.get("model", payload)
        self._inspect_model_definition(state["_extra_state"]["model_params"])
        head = self._active_head or "Default"
        definition = state["_extra_state"]["model_params"]
        selected = definition.get("model_dict", {}).get(head, definition)
        descriptor = selected.get("descriptor", {})
        self._descriptor_type = descriptor.get("type")
        prefix = f"model.{head}."
        expected = {}
        for key, value in state.items():
            if not key.startswith(prefix) or not isinstance(value, torch.Tensor):
                continue
            # Upstream pt_expt strips these compiled-runner duplicate tensors
            # and unwraps original_model before loading its eager network.
            if ".compiled_forward_lower." in key or "._task_" in key:
                continue
            name = key[len(prefix) :].replace("original_model.", "", 1)
            if name in expected:
                raise RuntimeError(f"Ambiguous DPA checkpoint tensor: {name}")
            expected[name] = value
        actual = {}
        for key, value in model.state_dict().items():
            if isinstance(value, torch.Tensor):
                name = key.removeprefix("model.Default.")
                actual[name] = value
        # The pinned upstream loader deliberately rebuilds these two integer
        # gather caches by broadcasting (pt_expt/descriptor/dpa4c.py). They are
        # not learned arrays. Record their removal, never ignore other keys.
        if descriptor.get("type") == "dpa4c":
            for suffix in ("angular_channel_index", "angular_harmonic_index"):
                name = f"atomic_model.descriptor.{suffix}"
                if name in expected and name not in actual:
                    if expected[name].dtype != torch.int64:
                        raise RuntimeError(f"Invalid DPA4C integer cache: {name}")
                    del expected[name]
                    self._checkpoint_migrations.append(f"upstream rebuilt {name}")
        # DeepMD 3.2.1 exposes ``emask.type_mask`` buffers derived from the
        # exclusion list rather than from checkpoint state. Ignore a missing
        # checkpoint key only when that key ends in ``emask.type_mask``, the
        # model declares no exclusions, and the runtime buffer is all ones.
        exclude_types = descriptor.get("exclude_types")
        exclusions_empty = exclude_types in (None, [], (), {})
        if exclusions_empty:
            for extra_name in sorted(set(actual) - set(expected)):
                if not extra_name.endswith("emask.type_mask"):
                    continue
                buffer = actual[extra_name]
                all_ones = False
                if isinstance(buffer, torch.Tensor):
                    if buffer.dtype == torch.bool:
                        all_ones = bool(buffer.all())
                    else:
                        all_ones = bool(torch.all(buffer == 1))
                if all_ones:
                    del actual[extra_name]
                    self._checkpoint_migrations.append(
                        f"upstream derived {extra_name} (all ones, no exclusions)"
                    )
        if not expected or expected.keys() != actual.keys():
            missing = sorted(actual.keys() - expected.keys())[:8]
            unused = sorted(expected.keys() - actual.keys())[:8]
            raise RuntimeError(
                "DPA checkpoint does not match the runtime network; refusing a "
                f"partial load. Missing tensors: {missing}; unused tensors: {unused}. "
                "Use the upstream implementation that produced this checkpoint."
            )
        widened: dict[str, list[str]] = {}
        for name, source in expected.items():
            loaded = actual[name]
            # Upstream's documented unbridged, non-spin DPA4 migration changes
            # only the schema marker: records from 1.1 on need no parameter
            # transformation and deepmd-kit 3.2.1 loads them as 1.5. All other
            # tensors must still compare exactly; never extend this to spin or
            # bridged descriptors.
            if (
                name == "atomic_model.descriptor.version_tensor"
                and descriptor.get("type") in {"dpa4", "sezm"}
                and descriptor.get("use_spin") is None
                and not descriptor.get("add_chg_spin_ebd", False)
                and selected.get("bridging_method") in {None, "None"}
                and descriptor.get("inner_clamp_f_inner") is None
                and source.numel() == loaded.numel() == 1
                and source.dtype == loaded.dtype == torch.float64
                and 1.1 <= float(source) < 1.5
                and float(loaded) == 1.5
            ):
                self._checkpoint_migrations.append(
                    f"upstream unbridged descriptor version {float(source)} -> 1.5"
                )
                continue
            note = tensor_load_verdict(name, source, loaded.detach().cpu())
            if note is not None:
                widened.setdefault(note.rsplit(" ", 1)[-1], []).append(name)
        for dtype_change, names in sorted(widened.items()):
            # A lossless widening keeps every stored value bit-identical; it is
            # recorded as a migration, never ignored, because it changes the
            # precision the run actually computes in.
            self._checkpoint_migrations.append(
                f"upstream widened {len(names)} tensor(s) "
                f"{dtype_change} while loading ({', '.join(sorted(names)[:4])}"
                f"{', …' if len(names) > 4 else ''})"
            )
        self._checkpoint_tensors_verified = True

    def _validate_charge_spin_atoms(self, atoms) -> None:
        """DPA-4.5 is a neutral singlet only in this round."""
        if not self._charge_spin_model or atoms is None:
            return
        info = getattr(atoms, "info", {})
        state = info.get("charge_spin")
        if state is not None:
            try:
                values = [float(value) for value in state]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "DPA-4.5 requires atoms.info['charge_spin'] to be "
                    f"[0, 1]; got {state!r}."
                ) from exc
            if values != [0.0, 1.0]:
                raise ValueError(
                    "DPA-4.5 is a neutral singlet only in this round: "
                    f"atoms.info['charge_spin']={state!r} is not [0, 1]."
                )
        charge = info.get("charge")
        if charge not in (None, 0, 0.0):
            raise ValueError(
                "DPA-4.5 is a neutral singlet only in this round: "
                f"non-neutral charge {charge!r} is refused."
            )
        spin = info.get("spin")
        if spin not in (None, 1, 1.0):
            raise ValueError(
                "DPA-4.5 is a neutral singlet only in this round: "
                f"non-singlet spin multiplicity {spin!r} is refused."
            )
        info["charge_spin"] = [0, 1]

    def _guard_charge_spin(self, calculator) -> None:
        """Refuse non-neutral-singlet structures for DPA-4.5 before running."""
        if not self._charge_spin_model:
            return
        calculate = getattr(calculator, "calculate", None)
        if not callable(calculate):
            return

        def checked(atoms=None, *args, **kwargs):
            target = atoms if atoms is not None else getattr(calculator, "atoms", None)
            self._validate_charge_spin_atoms(target)
            return calculate(target, *args, **kwargs)

        calculator.calculate = checked

    # ------------------------------------------------------------------
    # DPA_INFERENCE=frozen: cache, export, parity and identity
    # ------------------------------------------------------------------

    def _configure_frozen_env(self) -> None:
        """Pin the frozen inference policy before DeePMD is imported."""
        triton = os.environ.get("DP_TRITON_INFER")
        if triton is not None and str(triton).strip() == "3":
            raise ValueError(
                "DP_TRITON_INFER=3 lowers precision and is refused for "
                "DPA_INFERENCE=frozen. Use DP_TRITON_INFER=0, 1 or 2."
            )
        os.environ["DP_TF32_INFER"] = "0"
        os.environ["DP_AMP_INFER"] = "0"

    def _effective_inference_env(self) -> dict[str, str]:
        """The DP_*_INFER values that the archive is compiled against."""
        if str(self._device).strip().lower() == "cpu":
            triton = "0"
            cuda = "0"
        else:
            triton = str(os.environ.get("DP_TRITON_INFER", "2")).strip() or "2"
            cuda = str(os.environ.get("DP_CUDA_INFER", "1")).strip() or "1"
        return {
            "DP_TF32_INFER": "0",
            "DP_AMP_INFER": "0",
            "DP_TRITON_INFER": triton,
            "DP_CUDA_INFER": cuda,
        }

    def _gpu_cache_identity(self) -> tuple[str, str, str]:
        device = str(self._device).strip().lower()
        if device == "cpu":
            return "cpu", "", ""
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                index = int(device.split(":", 1)[1]) if ":" in device else 0
                if index >= torch.cuda.device_count():
                    index = 0
                props = torch.cuda.get_device_properties(index)
                return (
                    "cuda",
                    str(props.name),
                    f"{props.major}.{props.minor}",
                )
        except Exception:  # noqa: BLE001 - key records unknown instead of guessing
            pass
        return "cuda", "unknown", "unknown"

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _frozen_cache_root() -> Path:
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        return Path(base) / "mliport" / "dpa-frozen"

    @staticmethod
    def _distribution_version(name: str) -> str | None:
        from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

        try:
            return version(name)
        except PackageNotFoundError:
            return None

    def _compute_frozen_cache_key(self, env_values: dict[str, str]) -> str:
        device_type, gpu_name, capability = self._gpu_cache_identity()
        payload = {
            "checkpoint_sha256": self._file_sha256(self.model_path),
            "head": self._active_head or self._head or "",
            "descriptor_type": self._descriptor_type,
            "deepmd_version": installed_deepmd_version(),
            "torch_version": self._distribution_version("torch"),
            "device_type": device_type,
            "gpu_name": gpu_name,
            "compute_capability": capability,
            **env_values,
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _archive_name(self) -> str:
        return f"{self.model_path.stem}-ase_single.pt2"

    def _load_frozen_calculator(self, archive_path: Path):
        from deepmd.calculator import DP  # noqa: PLC0415

        return DP(model=str(archive_path), type_dict=None)

    @staticmethod
    def _close_calculator(calculator) -> None:
        import contextlib

        dp = getattr(calculator, "dp", None)
        close = getattr(dp, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                close()

    def _valid_cached_archive(self, final_dir: Path, key: str) -> Path | None:
        manifest_path = final_dir / "manifest.json"
        archive_path = final_dir / self._archive_name()
        if not manifest_path.is_file() or not archive_path.is_file():
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if manifest.get("key") != key:
            return None
        if manifest.get("archive_sha256") != self._file_sha256(archive_path):
            return None
        self._cached_manifest = manifest
        return archive_path

    def _resolve_frozen_runtime(self, eager):
        """Return a cached frozen calculator or a lazy first-export wrapper."""
        env_values = self._effective_inference_env()
        key = self._compute_frozen_cache_key(env_values)
        self._frozen_cache_key = key
        self._frozen_effective_env = env_values
        final_dir = self._frozen_cache_root() / key
        archive_path = self._valid_cached_archive(final_dir, key)
        self._frozen_info = {
            "dpa_inference": "frozen",
            "dpa_inference_env": dict(env_values),
            "dpa_frozen_cache_key": key,
            "dpa_frozen_cache_hit": False,
            "dpa_frozen_archive_sha256": None,
            "dpa_frozen_parity": None,
        }
        if archive_path is not None:
            manifest = getattr(self, "_cached_manifest", {}) or {}
            frozen = self._load_frozen_calculator(archive_path)
            self._guard_charge_spin(frozen)
            self._frozen_runtime_calc = frozen
            self._frozen_info.update(
                {
                    "dpa_frozen_cache_hit": True,
                    "dpa_frozen_archive_sha256": manifest.get("archive_sha256"),
                    "dpa_frozen_parity": manifest.get("parity"),
                }
            )
            return frozen
        # Cache miss: export + parity can only run with the run's first
        # structure, so wrap the validated eager calculator lazily.
        self._install_lazy_frozen(eager)
        return eager

    def _install_lazy_frozen(self, eager) -> None:
        original_calculate = eager.calculate

        def lazy(atoms=None, properties=None, system_changes=None):
            from ase.calculators.calculator import (  # noqa: PLC0415
                all_changes,
            )

            target = atoms if atoms is not None else getattr(eager, "atoms", None)
            if self._charge_spin_model:
                self._validate_charge_spin_atoms(target)
            if self._frozen_runtime_calc is None:
                self._export_and_check_parity(eager, original_calculate, target)
            frozen = self._frozen_runtime_calc
            if frozen is None:  # pragma: no cover - defensive
                raise RuntimeError("DPA frozen inference was not initialised.")
            frozen.calculate(
                target,
                properties=["energy"] if properties is None else properties,
                system_changes=all_changes
                if system_changes is None
                else system_changes,
            )
            eager.results = dict(frozen.results)
            # ASE compares this copy with the next request. Without it every
            # property of an unchanged structure would be computed again.
            eager.atoms = None if target is None else target.copy()

        eager.calculate = lazy

    def _export_and_check_parity(self, eager, eager_calculate, atoms):
        from ase.calculators.calculator import all_changes  # noqa: PLC0415

        if atoms is None:
            raise RuntimeError(
                "DPA_INFERENCE=frozen needs the run's structure to run the "
                "first-export parity gate."
            )
        key = self._frozen_cache_key
        assert key is not None
        root = self._frozen_cache_root()
        root.mkdir(parents=True, exist_ok=True)
        final_dir = root / key
        archive_name = self._archive_name()
        work = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=str(root)))
        export_calc = None
        frozen_temp = None
        try:
            copy_path = work / self.model_path.name
            shutil.copy2(self.model_path, copy_path)
            from deepmd.calculator import DP  # noqa: PLC0415

            export_calc = DP(
                model=str(copy_path),
                head=self._active_head,
                type_dict=None,
                freeze=True,
            )
            archive_temp = work / archive_name
            if not archive_temp.is_file():
                raise RuntimeError(
                    "Upstream freeze did not produce the expected .pt2 archive "
                    f"{archive_name!r}."
                )
            self._close_calculator(export_calc)
            export_calc = None
            gc.collect()
            frozen_temp = self._load_frozen_calculator(archive_temp)
            parity = self._parity_check(
                eager_calculate, eager, frozen_temp, atoms, all_changes
            )
            archive_sha = self._file_sha256(archive_temp)
            manifest = {
                "schema": "mliport.dpa-frozen/1",
                "key": key,
                "checkpoint_sha256": manifest_checkpoint(self.model_path),
                "head": self._active_head or self._head or "",
                "descriptor_type": self._descriptor_type,
                "deepmd_version": installed_deepmd_version(),
                "torch_version": self._distribution_version("torch"),
                "dpa_inference_env": dict(self._frozen_effective_env),
                "archive_name": archive_name,
                "archive_sha256": archive_sha,
                "parity": parity,
            }
            (work / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            self._close_calculator(frozen_temp)
            frozen_temp = None
            gc.collect()
            if final_dir.exists():
                shutil.rmtree(final_dir, ignore_errors=True)
            os.replace(work, final_dir)
            work = None  # type: ignore[assignment]
            final_archive = final_dir / archive_name
            if self._file_sha256(final_archive) != archive_sha:
                raise RuntimeError("Frozen DPA archive changed while caching.")
            frozen = self._load_frozen_calculator(final_archive)
            if self._charge_spin_model:
                self._apply_charge_spin_to(frozen)
            self._frozen_runtime_calc = frozen
            self._frozen_info.update(
                {
                    "dpa_frozen_cache_hit": False,
                    "dpa_frozen_archive_sha256": archive_sha,
                    "dpa_frozen_parity": parity,
                }
            )
            return frozen
        finally:
            if export_calc is not None:
                self._close_calculator(export_calc)
            if frozen_temp is not None:
                self._close_calculator(frozen_temp)
            if work is not None and Path(work).exists():
                shutil.rmtree(work, ignore_errors=True)

    def _apply_charge_spin_to(self, calculator) -> None:
        """Apply the neutral-singlet guard to a frozen calculator."""
        if not self._charge_spin_model:
            return
        calculate = calculator.calculate

        def checked(atoms=None, *args, **kwargs):
            target = atoms if atoms is not None else getattr(calculator, "atoms", None)
            self._validate_charge_spin_atoms(target)
            return calculate(target, *args, **kwargs)

        calculator.calculate = checked

    def _parity_check(
        self, eager_calculate, eager, frozen, atoms, all_changes
    ) -> dict[str, object]:
        import numpy as np  # noqa: PLC0415

        eager_atoms = atoms.copy()
        frozen_atoms = atoms.copy()
        eager_calculate(
            eager_atoms,
            properties=["energy", "forces"],
            system_changes=all_changes,
        )
        eager_energy = float(eager.results["energy"])
        eager_forces = np.asarray(eager.results["forces"], dtype=float)
        frozen.calculate(
            frozen_atoms,
            properties=["energy", "forces"],
            system_changes=all_changes,
        )
        frozen_energy = float(frozen.results["energy"])
        frozen_forces = np.asarray(frozen.results["forces"], dtype=float)
        if eager_forces.shape != frozen_forces.shape:
            raise RuntimeError(
                "DPA frozen parity check failed: force arrays have different "
                f"shapes ({eager_forces.shape} vs {frozen_forces.shape})."
            )
        n_atoms = max(1, len(atoms))
        delta_e = abs(frozen_energy - eager_energy) / n_atoms
        delta_f = (
            float(np.max(np.abs(frozen_forces - eager_forces))) if n_atoms else 0.0
        )
        result = {
            "energy_delta_eV_per_atom": delta_e,
            "max_force_delta_eV_per_A": delta_f,
            "threshold_energy_eV_per_atom": _FROZEN_PARITY_ENERGY_EV_PER_ATOM,
            "threshold_force_eV_per_A": _FROZEN_PARITY_FORCE_EV_PER_A,
            "passed": bool(
                delta_e <= _FROZEN_PARITY_ENERGY_EV_PER_ATOM
                and delta_f <= _FROZEN_PARITY_FORCE_EV_PER_A
            ),
        }
        if not result["passed"]:
            raise RuntimeError(
                "DPA frozen parity check failed against the eager model: "
                f"|dE|={delta_e:.3e} eV/atom (limit "
                f"{_FROZEN_PARITY_ENERGY_EV_PER_ATOM:.1e}), max|dF|={delta_f:.3e} "
                f"eV/A (limit {_FROZEN_PARITY_FORCE_EV_PER_A:.1e}). Refusing the run."
            )
        return result

    def _apply_device_env(self) -> None:
        """Validate process isolation; never reinterpret a visible ordinal."""
        from mliport.devices import require_isolated_visibility

        require_isolated_visibility(self._device, "DPA")

    @staticmethod
    def _preload_packaged_cuda_runtime() -> None:
        """Preload pip's optional CUDA runtime before importing DeepMD.

        The DeepMD wheel probes ``libcudart.so.12`` even for a CPU inference
        run. When ``nvidia-cuda-runtime-cu12`` is installed inside a venv its
        library directory is not necessarily on the dynamic-loader search
        path, producing a long but non-fatal error banner. Loading that exact
        packaged library globally avoids the false alarm. Absence of the
        optional package remains harmless.
        """
        try:
            import ctypes  # noqa: PLC0415
            from pathlib import Path  # noqa: PLC0415

            import nvidia.cuda_runtime  # type: ignore[import-not-found]  # noqa: PLC0415

            for root in nvidia.cuda_runtime.__path__:
                candidate = Path(root) / "lib" / "libcudart.so.12"
                if candidate.is_file():
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                    break
        except (ImportError, OSError):
            pass

    def _actual_device(self) -> str:
        """Best-effort actual device from the loaded DeepMD model, else 'unknown'.

        Per plan section 6.2 we never *guess* the device: if it cannot be read
        reliably from the backend we report ``'unknown'`` rather than echoing
        the requested value.
        """
        calc = self._calculator
        if calc is None:
            return "unknown"
        dp = getattr(calc, "dp", None)
        for attr in ("device", "_device"):
            d = getattr(dp, attr, None)
            if d:
                return str(d)
        return "unknown"

    @property
    def task(self) -> str:
        """PBC hint (``bulk``/``molecule``); DPA itself is task-agnostic."""
        return self._task

    @property
    def has_stress(self) -> bool:
        """Whether stress is supported."""
        return "stress" in self.implemented_properties

    def info(self) -> dict:
        """Return model metadata.

        Distinguishes ``requested_device`` (what the user asked for) from
        ``actual_device`` (what the backend reports, or ``'unknown'``). The
        legacy ``device`` key is kept (== requested) for backward-compatible
        output writers (plan section 6.2).
        """
        from mliport.devices import torch_model_identity

        self.get_calculator()
        evaluator = getattr(getattr(self._calculator, "dp", None), "deep_eval", None)
        identity = torch_model_identity(
            self._torch_model(self._calculator), self._device
        )
        actual = identity.get("actual_device_type", "unknown")
        if actual == "cuda":
            actual = f"cuda:{identity['actual_device_logical_index']}"
        return {
            **identity,
            "model_type": "dpa",
            "dpa_runtime": self._dpa_runtime,
            "deepmd_version": installed_deepmd_version(),
            "backend_profile": (
                "dpa-tensorflow-legacy"
                if self.model_path.suffix.lower() == ".pb"
                else "dpa-pytorch"
            ),
            "model_path": str(self.model_path),
            "requested_device": self._device,
            "actual_device": actual if actual != "unknown" else self._actual_device(),
            "device": self._device,
            "task": self._task,
            "head": self._head,
            "requested_head": self._head,
            "active_head": self._active_head,
            "available_heads": list(self._available_heads),
            "model_precision": identity.get(
                "model_precision", list(self._model_precision)
            ),
            "declared_model_precision": list(self._model_precision),
            "checkpoint_tensors_verified": self._checkpoint_tensors_verified,
            "checkpoint_migrations": list(self._checkpoint_migrations),
            "charge_spin": [0, 1] if self._charge_spin_model else None,
            "dpa_inference": self._dpa_inference,
            **self._frozen_info,
            "deepmd_evaluator": type(evaluator).__module__,
            "implemented_properties": self.implemented_properties,
            "has_stress": self.has_stress,
        }


def _deepmd_precisions(model_def: dict) -> list[str]:
    """Collect explicitly declared DeepMD descriptor/fitting precisions."""
    values: set[str] = set()

    def visit(value) -> None:
        if isinstance(value, dict):
            precision = value.get("precision")
            if isinstance(precision, str):
                values.add(precision)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(model_def)
    return sorted(values)


def _charge_spin_embedding(selected: dict) -> bool:
    """Whether the selected DPA branch reads ``atoms.info["charge_spin"]``."""
    if not isinstance(selected, dict):
        return False
    descriptor = selected.get("descriptor", {})
    if not isinstance(descriptor, dict):
        return False
    return bool(descriptor.get("add_chg_spin_ebd")) or (
        descriptor.get("default_chg_spin") is not None
    )


def manifest_checkpoint(path: Path) -> str:
    """SHA-256 of the source checkpoint recorded in the frozen manifest."""
    return DPACalculatorWrapper._file_sha256(path)

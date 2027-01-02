"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Modified for the mliport project: multi-engine MLIP support (UMA/MACE/DPA/GRACE).
Unified execution engine for MLIP calculations.

Provides CalculationEngine as the single entry point for CLI, TUI, and API.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from mliport.backend_selection import (
    ALL_CALCULATOR_OPTION_KEYS,
    TORCH_BACKENDS,
    canonical_model_type,
)
from mliport.base_calculator import BaseMLIPCalculator
from mliport.config.defaults import BUILTIN_DEFAULTS
from mliport.logger import LiveRunLogger, follow_log_command
from mliport.protocols import CancellationRequested, ProgressCallback, ProgressEvent
from mliport.timing import RunTiming, append_timing_to_outputs, timing_log_lines

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from typing import Any, Literal

    from ase import Atoms


#: Calculator keys that may arrive through the deprecated ``options`` bag
#: (``cpu_threads`` is derived from ``torch_num_threads`` and never accepted).
_LEGACY_CALC_OPTION_KEYS = ALL_CALCULATOR_OPTION_KEYS - {"cpu_threads"}


@dataclass
class EngineConfig:
    """Unified configuration for all calculation types and interfaces.

    Fields:
        calc_type: sp, opt, md, neb, or batch.
        model_path: Path to model checkpoint/file.
        model_type: MLIP engine (uma, mace, dpa, grace).
        task: Task type. UMA: omat/omol/...; others: bulk/molecule.
        device: cpu, cuda, gpu or cuda:N.
        inference_mode: default or turbo (UMA only; non-default values are
            rejected for other engines).
        output_dir: Directory for output files.
        job_name: Optional job name.
        calculator_options: Engine-specific options that reach the underlying
            ASE calculator (e.g. MACE ``default_dtype``/``head``, UMA
            ``inference_mode``/``torch_num_threads``). Plan section 11.1.
        run_options: Calc-type-specific parameters (fmax, temperature, ...).
        settings: Resolved output/global settings consumed by the engine.
        options: *Deprecated* untyped bag. Kept for backward compatibility;
            routed into run/calculator options on first use with a
            DeprecationWarning. New code should use the two fields above.
        torch_num_threads: CPU intra-op thread count. The historical field name
            is retained for compatibility; it controls PyTorch for
            UMA/MACE and DPA PyTorch models, and TensorFlow for GRACE. Legacy
            DPA TensorFlow ``.pb`` models use their DeepMD backend settings.
        activation_checkpointing: GPU memory saving (UMA; overrides
            inference_mode preset).
        strict_config: When True, unknown option keys raise instead of warn
            (plan section 10).
        detach: If True, submit as background job.
        overwrite: Allow replacing calculation outputs that already exist in
            the final output directory. The default refuses them, so a rerun
            can never silently destroy a previous trajectory or a VASP
            OUTCAR/CONTCAR in the same directory.
        resume: Batch only. Continue an earlier batch in the same output
            directory: finished structures recorded under an identical batch
            manifest are reused, everything else runs again.
    """

    calc_type: Literal["sp", "opt", "md", "neb", "batch"]
    model_path: Path
    # No implicit backend: EngineConfig() without a model_type fails closed.
    model_type: str = ""
    # Task default follows the backend (UMA: omat; others: explicit PBC bulk).
    task: str = ""
    device: str = "cpu"
    inference_mode: str = "default"
    output_dir: Path = field(default_factory=lambda: Path("./results"))
    job_name: str | None = None
    calculator_options: dict = field(default_factory=dict)
    run_options: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    # Deprecated; kept for backward compatibility (plan section 11).
    options: dict = field(default_factory=dict)
    torch_num_threads: int | None = None
    activation_checkpointing: bool | None = None
    strict_config: bool = True
    detach: bool = False
    overwrite: bool = False
    resume: bool = False

    def __post_init__(self) -> None:
        from mliport.backend_selection import (  # noqa: PLC0415
            UMA_ALIASES,
            default_task_for,
            require_model_type,
        )

        self.model_type = require_model_type(self.model_type)
        task = str(self.task).strip().lower()
        self.task = task if task else default_task_for(self.model_type)
        if self.model_type not in UMA_ALIASES and self.task not in {"bulk", "molecule"}:
            raise ValueError(
                f"Invalid task {self.task!r} for engine {self.model_type!r}. "
                "Non-UMA engines require the explicit PBC semantic 'bulk' or "
                "'molecule'."
            )

    @classmethod
    def from_resolved(cls, resolved: Any) -> EngineConfig:
        """Build an EngineConfig from a :class:`ResolvedConfig`.

        This is the bridge between the layered config resolver and the
        execution engine: CLI/API build a resolved config and hand it here so
        the engine receives cleanly split calculator/run options.
        """
        run_options = dict(resolved.run_options)
        # Safety options live in ResolvedConfig.settings so they do not get
        # mistaken for arbitrary runner kwargs.  Copy the one guard currently
        # implemented by MDRunner/NEBRunner into their typed option bags.
        # Without this bridge, [safety] fmax_abort would be recorded in
        # resolved_config.json but silently have no effect on execution.
        if resolved.calc_type in {"md", "neb"} and "fmax_abort" in resolved.settings:
            run_options.setdefault("fmax_abort", resolved.settings["fmax_abort"])

        return cls(
            calc_type=resolved.calc_type,
            model_path=Path(resolved.model_path) if resolved.model_path else Path(""),
            model_type=resolved.model_type,
            task=resolved.task,
            device=resolved.device,
            inference_mode=resolved.inference_mode,
            calculator_options=dict(resolved.calculator_options),
            run_options=run_options,
            settings=dict(resolved.settings),
            torch_num_threads=(
                resolved.calculator_options.get("torch_num_threads")
                or resolved.settings.get("torch_num_threads")
            ),
            activation_checkpointing=resolved.calculator_options.get(
                "activation_checkpointing"
            ),
            strict_config=resolved.strict,
        )


class CalculationEngine:
    """Unified execution engine for MLIP calculations.

    Use CalculationEngine.from_config() to create an instance, then
    call run(), run_async(), run_neb(), or run_batch().
    """

    VALID_CALC_TYPES: ClassVar[set[str]] = {
        "sp",
        "opt",
        "md",
        "neb",
        "batch",
        "confsearch",
    }

    def __init__(self, config: EngineConfig):
        self.config = config
        self._output_claimed = False
        self._validate()

    @classmethod
    def from_config(cls, config: EngineConfig) -> CalculationEngine:
        return cls(config)

    def _validate(self) -> None:
        if self.config.calc_type not in self.VALID_CALC_TYPES:
            raise ValueError(
                f"Unknown calc_type '{self.config.calc_type}'. "
                f"Must be one of: {', '.join(self.VALID_CALC_TYPES)}"
            )
        if self.config.model_type == "nep":
            self._validate_nep_selection()
        if (
            self.config.calc_type == "md"
            and str(self._effective_run_options().get("ensemble", "NVT")).upper()
            == "NPT"
            and canonical_model_type(self.config.model_type)
            not in {"uma", "mace", "grace", "dpa", "sevennet", "hyff"}
        ):
            raise ValueError(
                "NPT supports UMA/MACE/GRACE/DPA/SevenNet/HyFF ASE runtimes only"
            )
        if canonical_model_type(self.config.model_type) == "hyff":
            hyff_engine = str(
                self._effective_calculator_options().get("hyff_engine", "eager")
            ).lower()
            if hyff_engine == "fast":
                run_opts = self._effective_run_options()
                if (
                    self.config.calc_type == "md"
                    and str(run_opts.get("ensemble", "NVT")).upper() == "NPT"
                ) or (
                    self.config.calc_type == "opt"
                    and bool(run_opts.get("cell_opt", False))
                ):
                    raise ValueError(
                        "HYFF_ENGINE=fast is refused for NPT and cell "
                        "optimisation (upstream fast engine falls back "
                        "silently after large cell changes); use eager."
                    )
        # Validate option keys against the central schema (plan section 10).
        # In strict mode unknown / mistyped keys raise; otherwise they warn,
        # preserving the historical non-fatal behaviour.
        from mliport.config.schema import get_schema  # noqa: PLC0415

        schema = get_schema()
        merged: dict[str, Any] = {}
        merged.update(self._effective_calculator_options())
        merged.update(self._effective_run_options())
        errors = schema.validate_dict(
            merged,
            strict=self.config.strict_config,
            context=f"calc_type={self.config.calc_type}",
        )
        if self.config.strict_config and errors:
            raise ValueError(
                "Strict config validation failed:\n  - " + "\n  - ".join(errors)
            )
        for err in errors:
            warnings.warn(err)
        # Non-strict mode: still warn about unknown keys (with a typo hint) so
        # silent typos remain visible, matching the historical behaviour.
        if not self.config.strict_config:
            for key in merged:
                if schema.resolve(key) is None:
                    suggestion = schema.suggest(key)
                    hint = f" Did you mean {suggestion[0]!r}?" if suggestion else ""
                    warnings.warn(
                        f"Unknown option {key!r} for "
                        f"calc_type '{self.config.calc_type}'.{hint}"
                    )

    # Calculator-option keys that may live in the legacy ``options`` dict and
    # must be routed to ``calculator_options`` for backward compatibility.
    _CALC_OPTION_KEYS: ClassVar[frozenset[str]] = _LEGACY_CALC_OPTION_KEYS

    # ------------------------------------------------------------------
    # NEP dual-runtime dispatch (PR #61 sections B/C/D)
    # ------------------------------------------------------------------
    @property
    def nep_runtime(self) -> str | None:
        """The explicit NEP runtime (``ase``/``gpumd``), or ``None``.

        ``None`` for every non-NEP backend; NEP itself is fail-closed without
        an explicit runtime, so a NEP config never reports ``None`` here after
        :meth:`_validate_nep_selection` has run.
        """
        if self.config.model_type != "nep":
            return None
        value = self._effective_calculator_options().get("nep_runtime")
        return None if value is None else str(value).strip().lower()

    @property
    def uses_native_gpumd(self) -> bool:
        """True when this run must be executed by the native GPUMD runner.

        The native path is a job-level external process, so it must never be
        routed through :class:`CalculatorFactory`/an ASE runner (PR #61 A.5).
        """
        from mliport.backend_selection import NATIVE_NEP_RUNTIMES  # noqa: PLC0415

        return self.nep_runtime in NATIVE_NEP_RUNTIMES

    def _validate_nep_selection(self) -> None:
        """Fail closed on an invalid NEP runtime/device/workflow combination.

        Runs before any model import, GPU claim or output directory creation so
        an unsupported request never leaves half a run behind.
        """
        from mliport.backend_selection import (  # noqa: PLC0415
            normalize_device_for_nep,
            normalize_nep_runtime,
            require_nep_support,
        )

        runtime = normalize_nep_runtime(self.nep_runtime)
        self.config.device = normalize_device_for_nep(runtime, self.config.device)
        require_nep_support(runtime, self.config.calc_type)
        if self.config.torch_num_threads is not None:
            raise ValueError(
                "TORCH_NUM_THREADS/--cpu-threads is a PyTorch/TensorFlow control "
                "and has no effect on a NEP potential (Calorine CPU inference and "
                "native gpumd are not PyTorch). Remove it instead of recording a "
                "thread setting that does not execute."
            )
        from mliport.gpumd.process import resolve_gpumd_executable  # noqa: PLC0415

        command = self._effective_calculator_options().get("nep_gpumd_command")
        self._resolved_gpumd_command: str | None = None
        self._resolved_gpumd_source: str | None = None
        if runtime != "ase" or self.config.device != "cpu":
            try:
                resolved_path, resolved_source = resolve_gpumd_executable(
                    command, runtime="gpumd" if runtime == "ase" else runtime
                )
            except (FileNotFoundError, PermissionError) as exc:
                raise ValueError(str(exc)) from exc
            self._resolved_gpumd_command = str(resolved_path)
            self._resolved_gpumd_source = resolved_source
        if runtime == "wpe" and Path(self.config.model_path).is_file():
            from mliport.gpumd.wpe import require_supported_model  # noqa: PLC0415

            require_supported_model(self.config.model_path)

    def _effective_calculator_options(self) -> dict:
        """Return calculator options, merging legacy ``options`` calc keys."""
        opts = dict(self.config.calculator_options)
        if self.config.options:
            for key in self._CALC_OPTION_KEYS:
                if key in self.config.options and key not in opts:
                    opts[key] = self.config.options[key]
        return opts

    def _effective_run_options(self) -> dict:
        """Return run options, falling back to the legacy ``options`` dict."""
        if self.config.run_options:
            return dict(self.config.run_options)
        if self.config.options:
            warnings.warn(
                "EngineConfig.options is deprecated; use calculator_options "
                "and run_options instead (plan section 11).",
                DeprecationWarning,
                stacklevel=2,
            )
            return {
                k: v
                for k, v in self.config.options.items()
                if k not in self._CALC_OPTION_KEYS
            }
        return {}

    def _create_calculator(self) -> BaseMLIPCalculator:
        from mliport.calculators.factory import CalculatorFactory  # noqa: PLC0415

        calc_opts = self._effective_calculator_options()
        backend = canonical_model_type(self.config.model_type)
        if backend == "nep" and self.config.device != "cpu":
            # Calorine GPUNEP writes inputs, launches gpumd and reads outputs on
            # every ASE evaluation.  Saying so once, loudly, prevents a user
            # from reading an ASE-MD steps/s number as native GPUMD throughput.
            warnings.warn(
                "NEP_RUNTIME=ase on a CUDA device runs Calorine GPUNEP: every "
                "ASE calculator evaluation starts a gpumd subprocess. This is "
                "coordination-expensive and must not be reported as native "
                "GPUMD MD performance; use NEP_RUNTIME=gpumd for continuous MD.",
                stacklevel=2,
            )
        # Apply a user-selected thread limit to every PyTorch backend before
        # its model is imported/constructed. UMA also receives the value in its
        # InferenceSettings below.
        if self.config.torch_num_threads is not None and backend in TORCH_BACKENDS:
            import torch  # noqa: PLC0415

            torch.set_num_threads(self.config.torch_num_threads)
        # The UMA-only top-level fields feed the calculator for UMA engines;
        # they are intentionally NOT forwarded to MACE/DPA/GRACE (which would
        # otherwise trigger a cross-engine warning in the factory).
        if backend == "uma":
            calc_opts.setdefault("inference_mode", self.config.inference_mode)
            if self.config.torch_num_threads is not None:
                calc_opts.setdefault("torch_num_threads", self.config.torch_num_threads)
            if self.config.activation_checkpointing is not None:
                calc_opts.setdefault(
                    "activation_checkpointing", self.config.activation_checkpointing
                )
        elif backend == "grace" and self.config.torch_num_threads is not None:
            calc_opts.setdefault("cpu_threads", self.config.torch_num_threads)
        # Engine built-in calculator defaults come from the single defaults
        # source (GRACE: polite TensorFlow allocation and the neighbour cache;
        # MACE: accuracy-first float64). Higher config layers override them.
        for key, value in BUILTIN_DEFAULTS.get(f"calculator.{backend}", {}).items():
            if value is not None:
                calc_opts.setdefault(key, value)
        try:
            return CalculatorFactory.create(
                model_type=self.config.model_type,
                model_path=self.config.model_path,
                device=self.config.device,
                task=self.config.task,
                strict=self.config.strict_config,
                **calc_opts,
            )
        except Exception as exc:
            from mliport.devices import cuda_failure_guidance  # noqa: PLC0415

            guidance = cuda_failure_guidance(
                exc, requested_device=self.config.device, backend=backend
            )
            if guidance is None:
                raise
            raise RuntimeError(guidance) from exc

    @property
    def output_dir(self) -> Path:
        """Final output directory, including an optional job-name subdirectory."""
        if self.config.job_name:
            return self.config.output_dir / self.config.job_name
        return self.config.output_dir

    @contextlib.contextmanager
    def output_directory_claim(self) -> Iterator[Path]:
        """Own the final output directory for the duration of a run.

        Refuses existing calculation outputs unless ``overwrite`` is set and
        holds an exclusive lock, so a rerun or a concurrent second run cannot
        destroy another calculation's trajectory or provenance. Re-entrant for
        the same engine: frontends claim the directory before writing
        ``resolved_config.json`` and the run itself then reuses that claim.
        """
        from mliport.run_directory import (  # noqa: PLC0415
            ensure_output_available,
            run_directory_lock,
        )

        output = self.output_dir
        if self._output_claimed:
            yield output
            return
        if self.config.resume:
            if self.config.calc_type != "batch":
                raise ValueError("resume is only supported for batch runs.")
            if self.config.overwrite:
                raise ValueError("resume and overwrite are mutually exclusive.")
            # The batch runner verifies batch_manifest.json before reusing
            # anything, so existing outputs are expected here, not refused.
        else:
            ensure_output_available(output, overwrite=self.config.overwrite)
        with run_directory_lock(output):
            self._output_claimed = True
            try:
                yield output
            finally:
                self._output_claimed = False

    @property
    def run_log_path(self) -> Path:
        """Path of the continuously flushed log for this run."""
        return (self.output_dir / "run.log").resolve()

    def _create_runner(
        self, calculator, progress_callback=None, log_fn=None, cancel_event=None
    ):
        from mliport.runners.md import MDRunner  # noqa: PLC0415
        from mliport.runners.optimization import OptimizationRunner  # noqa: PLC0415
        from mliport.runners.singlepoint import SinglePointRunner  # noqa: PLC0415

        opts = self._effective_run_options()

        def option(calc_type: str, key: str) -> Any:
            """Run option, else the single-source built-in default."""
            return opts.get(key, BUILTIN_DEFAULTS[calc_type][key])

        common = {
            "calculator": calculator,
            "output_dir": self.config.output_dir,
            "charge": opts.get("charge"),
            "spin": opts.get("spin"),
            "write_outcar": self.config.settings.get("write_outcar", True),
            "write_forces": self.config.settings.get("write_forces", True),
            "write_stress": self.config.settings.get("write_stress", True),
            "write_json": self.config.settings.get("write_json", True),
            "verbose": False,
            "job_name": self.config.job_name,
            "log_fn": log_fn,
            "progress_callback": progress_callback,
            "cancel_event": cancel_event,
        }

        if self.config.calc_type == "sp":
            return SinglePointRunner(**common)
        elif self.config.calc_type == "opt":
            return OptimizationRunner(
                fmax=option("opt", "fmax"),
                max_steps=option("opt", "max_steps"),
                optimizer=option("opt", "optimizer"),
                cell_opt=option("opt", "cell_opt"),
                fix_symmetry=option("opt", "fix_symmetry"),
                **common,
            )
        elif self.config.calc_type == "md":
            return MDRunner(
                ensemble=option("md", "ensemble"),
                temperature=option("md", "temperature"),
                timestep=option("md", "timestep"),
                steps=option("md", "steps"),
                equilibration_steps=option("md", "equilibration_steps"),
                thermostat=option("md", "thermostat"),
                pressure_gpa=option("md", "pressure_gpa"),
                npt_tdamp=option("md", "npt_tdamp"),
                npt_pdamp=option("md", "npt_pdamp"),
                npt_tchain=option("md", "npt_tchain"),
                npt_pchain=option("md", "npt_pchain"),
                npt_tloop=option("md", "npt_tloop"),
                npt_ploop=option("md", "npt_ploop"),
                friction=option("md", "friction"),
                bussi_tau=option("md", "bussi_tau"),
                nhc_tdamp=option("md", "nhc_tdamp"),
                nhc_tchain=option("md", "nhc_tchain"),
                nhc_tloop=option("md", "nhc_tloop"),
                save_interval=option("md", "save_interval"),
                # NVE is energy-conserving: pre-relaxing first moves the
                # structure to a 0 K minimum and changes the conserved-energy
                # baseline, so default it OFF for NVE (still ON for NVT to avoid
                # explosions). An explicit user setting always wins.
                pre_relax=opts.get(
                    "pre_relax",
                    str(option("md", "ensemble")).upper() == "NVT",
                ),
                pre_relax_steps=option("md", "pre_relax_steps"),
                pre_relax_fmax=option("md", "pre_relax_fmax"),
                seed=opts.get("seed"),
                velocity_policy=opts.get("velocity_policy", "auto"),
                com_policy=option("md", "com_policy"),
                raw_forces_storage=option("md", "raw_forces_storage"),
                pre_relax_mode=opts.get("pre_relax_mode", "none"),
                fmax_abort=opts.get(
                    "fmax_abort", BUILTIN_DEFAULTS["safety"]["fmax_abort"]
                ),
                write_trajectory=self.config.settings.get("write_trajectory", True),
                write_xdatcar=self.config.settings.get("write_xdatcar", True),
                **common,
            )
        else:
            raise ValueError(f"Unknown calc_type: {self.config.calc_type}")

    def preflight_input(self, atoms: Atoms) -> None:
        """Early MD structure gate, before any backend or output is created."""
        if self.config.calc_type != "md":
            return
        from mliport.runners.md import MDRunner  # noqa: PLC0415

        opts = self._effective_run_options()
        MDRunner.preflight_nhc_constraints(
            atoms,
            ensemble=opts.get("ensemble", BUILTIN_DEFAULTS["md"]["ensemble"]),
            thermostat=opts.get("thermostat", BUILTIN_DEFAULTS["md"]["thermostat"]),
        )

    def run(
        self,
        atoms: Atoms,
        progress_callback: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        log_fn: Any | None = None,
        started_at: float | None = None,
    ) -> dict[str, Any]:
        """Run calculation synchronously.

        Args:
            atoms: ASE Atoms object.
            progress_callback: Optional callback for progress events.
            cancel_event: Optional threading.Event for cooperative cancellation.
            log_fn: Optional callback receiving live log messages.
            started_at: Monotonic timestamp when the user requested the run.

        Returns:
            Results dictionary.
        """
        self.preflight_input(atoms)
        with self.output_directory_claim():
            return self._run_claimed(
                atoms,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
                log_fn=log_fn,
                started_at=started_at,
            )

    def _run_claimed(
        self,
        atoms: Atoms,
        *,
        progress_callback: ProgressCallback | None,
        cancel_event: threading.Event | None,
        log_fn: Any | None,
        started_at: float | None,
    ) -> dict[str, Any]:
        self.preflight_input(atoms)
        with LiveRunLogger(self.run_log_path, callback=log_fn) as run_logger:
            run_logger(f"Output directory: {self.output_dir.resolve()}")
            run_logger(f"Live log: {self.run_log_path}")
            run_logger(f"Follow live output: {follow_log_command(self.run_log_path)}")
            run_logger(
                f"Loading {self.config.model_type.upper()} model on "
                f"{self.config.device}: {self.config.model_path}"
            )
            if progress_callback is not None:
                progress_callback(
                    ProgressEvent(
                        phase="loading_model",
                        message="Loading model and preparing calculation...",
                    )
                )

            if self.uses_native_gpumd:
                # PR #61 A.5/D.3: the native runtime is a job-level external
                # process.  It gets its own runner; no ASE calculator is built
                # and no ASE integrator ever touches this run.
                runner = self._create_gpumd_runner(
                    progress_callback=progress_callback,
                    log_fn=run_logger,
                    cancel_event=cancel_event,
                )
            else:
                calculator = self._create_calculator()
                runner = self._create_runner(
                    calculator,
                    progress_callback=progress_callback,
                    log_fn=run_logger,
                    cancel_event=cancel_event,
                )
            try:
                return runner.execute(atoms, started_at=started_at)
            except CancellationRequested as exc:
                run_logger(f"Calculation cancelled: {exc}", "warning")
                raise
            except Exception as exc:
                run_logger(f"Calculation failed: {exc}", "error")
                raise

    def _create_gpumd_runner(
        self, progress_callback=None, log_fn=None, cancel_event=None
    ):
        """Build the native GPUMD runner for ``NEP_RUNTIME=gpumd``.

        Imported lazily so a NEP-ASE (or any other) installation never needs
        the native package on its import path.

        The native path is a job-level external process (PR #61 A.5): one
        ``gpumd`` process performs the whole simulation, so this runner is
        handed an *identity* object rather than an ASE calculator.
        """
        from mliport.gpumd.runner import (  # noqa: PLC0415
            NativeGPUMDRunner,
            NEPGPUMDIdentity,
        )

        opts = self._effective_run_options()
        calc_opts = self._effective_calculator_options()

        def option(calc_type: str, key: str) -> Any:
            return opts.get(key, BUILTIN_DEFAULTS[calc_type][key])

        visible = None
        if self.config.device != "cpu":
            # The native path must run on the GPU the user (or the queue
            # lease) asked for, and the run must record the UUID it used.
            from mliport.devices import resolve_visible_device  # noqa: PLC0415

            resolved_device = resolve_visible_device(self.config.device)
            visible = None if resolved_device is None else resolved_device.uuid

        identity = NEPGPUMDIdentity(
            task=self.config.task,
            model_path=str(self.config.model_path),
            extra={
                "nep_runtime": self.nep_runtime,
                "device_requested": self.config.device,
                "per_call_subprocess": False,
                "native_single_process": True,
            },
        )
        common = {
            "engine": identity,
            "output_dir": self.config.output_dir,
            "gpumd_command": self._resolved_gpumd_command
            or calc_opts.get("nep_gpumd_command"),
            "gpumd_source": self._resolved_gpumd_source,
            "nep_path": str(self.config.model_path),
            "task": self.config.task,
            "device": self.config.device,
            "cuda_visible_devices": visible,
            "verbose": False,
            "job_name": self.config.job_name,
            "log_fn": log_fn,
            "progress_callback": progress_callback,
            "cancel_event": cancel_event,
            "write_json": self.config.settings.get("write_json", True),
            # ``--overwrite`` is the user's explicit permission to reuse the
            # directory; the runner then moves the previous raw tree aside
            # instead of appending to it.
            "allow_existing_native": bool(self.config.overwrite),
            "nep_runtime": self.nep_runtime,
            "identity_extra": {
                "nep_runtime": self.nep_runtime,
                "device_requested": self.config.device,
                "actual_device_uuid": visible,
                "per_call_subprocess": False,
                "native_single_process": True,
            },
        }
        if self.config.calc_type == "sp":
            return NativeGPUMDRunner(calc_type="sp", **common)
        if self.config.calc_type == "opt":
            return NativeGPUMDRunner(
                calc_type="opt",
                fmax=option("opt", "fmax"),
                max_steps=option("opt", "max_steps"),
                optimizer=option("opt", "optimizer"),
                **common,
            )
        if self.config.calc_type == "md":
            return NativeGPUMDRunner(
                calc_type="md",
                ensemble=option("md", "ensemble"),
                temperature=option("md", "temperature"),
                timestep_fs=option("md", "timestep"),
                steps=option("md", "steps"),
                thermostat=option("md", "thermostat"),
                friction_per_fs=option("md", "friction"),
                bussi_tau_fs=option("md", "bussi_tau"),
                nhc_tdamp_fs=option("md", "nhc_tdamp"),
                dump_interval=option("md", "save_interval"),
                seed=opts.get("seed"),
                **common,
            )
        raise ValueError(
            f"calc_type={self.config.calc_type!r} is not handled by the native "
            "GPUMD runner"
        )

    def run_neb(
        self,
        resolved: Any,
        *,
        initial: Atoms | None = None,
        final: Atoms | None = None,
        resume: str | Path | None = None,
        atom_map=None,
        image_shifts=None,
        progress_callback: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        log_fn: Any | None = None,
    ) -> dict[str, Any]:
        """Run the public NEB workflow with one shared model instance."""
        if self.config.calc_type != "neb" or resolved.calc_type != "neb":
            raise ValueError("run_neb requires calc_type='neb'")

        from mliport.neb.workflow import (  # noqa: PLC0415
            _preflight_new_output,
            _run_directory_lock,
            _run_neb_workflow_locked,
            checkpoint_run_directory,
            options_from_resolved,
        )

        # Reject invalid scientific options before importing/loading a backend.
        options_from_resolved(resolved)
        output = self.output_dir.resolve()
        if resume is None:
            _preflight_new_output(output)
        elif output != checkpoint_run_directory(resume):
            raise ValueError(
                "Resume output differs from the checkpoint's original run directory"
            )

        # Own the run directory before opening/truncating its log or loading a
        # potentially large model. This closes the race where two frontends
        # could both load a model before the workflow-level lock was acquired.
        with _run_directory_lock(output):  # noqa: SIM117 - keep lock/log nesting explicit
            with LiveRunLogger(self.run_log_path, callback=log_fn) as run_logger:
                run_logger(f"Output directory: {output}")
                run_logger(f"Live log: {self.run_log_path}")
                run_logger(
                    f"Follow live output: {follow_log_command(self.run_log_path)}"
                )
                run_logger(
                    f"Loading {self.config.model_type.upper()} model on "
                    f"{self.config.device}: {self.config.model_path}"
                )
                if progress_callback is not None:
                    progress_callback(
                        ProgressEvent(
                            phase="loading_model",
                            message=(
                                "Loading one model instance for serial NEB images..."
                            ),
                        )
                    )
                calculator = self._create_calculator()

                def forward_progress(event) -> None:
                    # Optimizer/pre-flight progress belongs in run.log too, not
                    # only in a frontend callback that the CLI does not attach.
                    if event.message:
                        run_logger(event.message)
                    if progress_callback is not None:
                        progress_callback(event)

                try:
                    result = _run_neb_workflow_locked(
                        calculator,
                        resolved,
                        output_dir=output,
                        initial=initial,
                        final=final,
                        resume=resume,
                        atom_map=atom_map,
                        image_shifts=image_shifts,
                        verbose=False,
                        progress_callback=forward_progress,
                        cancel_event=cancel_event,
                    )
                except CancellationRequested as exc:
                    run_logger(f"NEB calculation cancelled: {exc}", "warning")
                    raise
                except Exception as exc:
                    run_logger(f"NEB calculation failed: {exc}", "error")
                    raise
                if progress_callback is not None:
                    progress_callback(
                        ProgressEvent(
                            phase="done",
                            message=(
                                f"NEB workflow finished with status {result['status']}"
                            ),
                        )
                    )
                return result

    def run_confsearch(
        self,
        resolved: Any,
        *,
        output_dir: str | Path | None = None,
        resume: bool = False,
        dry_run: bool = False,
        allow_cycle_change: bool = False,
        log_fn: Any | None = None,
    ) -> dict[str, Any]:
        """Run (or resume) the public confsearch workflow with one model."""
        if self.config.calc_type != "confsearch" or resolved.calc_type != "confsearch":
            raise ValueError("run_confsearch requires calc_type='confsearch'")
        from mliport.confsearch.workflow import (  # noqa: PLC0415
            run_confsearch_workflow,
        )

        output = (
            Path(output_dir).expanduser().resolve()
            if output_dir is not None
            else self.output_dir
        )
        if dry_run:
            return run_confsearch_workflow(
                None, resolved, output_dir=output, dry_run=True, log_fn=log_fn
            ).results
        if resume:
            if not output.is_dir():
                raise ValueError(
                    f"Cannot resume: {output} is not an existing run directory"
                )
            # Spec 11.1 revision 5: resume takes the same run-directory lock as
            # a new run, so two frontends can never append to one run.log or
            # checkpoint at the same time.
            from mliport.run_directory import run_directory_lock  # noqa: PLC0415

            with run_directory_lock(output):
                calculator = self._create_calculator()
                return run_confsearch_workflow(
                    calculator,
                    resolved,
                    output_dir=output,
                    resume=True,
                    allow_cycle_change=allow_cycle_change,
                    log_fn=log_fn,
                ).results
        with self.output_directory_claim() as claimed:
            if claimed != output:
                raise ValueError(
                    "confsearch output must be the engine's claimed output directory"
                )
            calculator = self._create_calculator()
            return run_confsearch_workflow(
                calculator, resolved, output_dir=output, log_fn=log_fn
            ).results

    async def run_async(
        self,
        atoms: Atoms,
        log_fn: Any | None = None,
        started_at: float | None = None,
    ) -> AsyncIterator[ProgressEvent]:
        """Run calculation asynchronously, yielding progress events.

        The actual computation runs in a thread pool; progress events
        are bridged back to the asyncio loop via a queue.

        Cooperative cancellation: when the async generator is cancelled,
        a threading.Event is set so the worker thread can stop early.
        The finally block waits for the thread with a timeout to avoid
        blocking indefinitely on long-running simulations.

        Args:
            atoms: ASE Atoms object.
            log_fn: Optional callback receiving live log messages.
            started_at: Monotonic timestamp when the user requested the run.

        Yields:
            ProgressEvent at each phase transition.
        """
        queue: asyncio.Queue[ProgressEvent | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        cancel_event = threading.Event()

        def progress_callback(event: ProgressEvent) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def blocking_work() -> dict[str, Any]:
            try:
                return self.run(
                    atoms,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                    log_fn=log_fn,
                    started_at=started_at,
                )
            except CancellationRequested as exc:
                # Normal cancellation — emit a "cancelled" event, not "error"
                event = ProgressEvent(
                    phase="cancelled",
                    message=str(exc),
                )
                loop.call_soon_threadsafe(queue.put_nowait, event)
                raise
            except Exception as exc:
                event = ProgressEvent(
                    phase="error",
                    message=f"Calculation failed: {exc}",
                )
                loop.call_soon_threadsafe(queue.put_nowait, event)
                raise

        task = loop.run_in_executor(None, blocking_work)
        _cancelled = False

        try:
            while True:
                event = await queue.get()
                yield event
                if event.phase in ("done", "error", "cancelled"):
                    break
        except asyncio.CancelledError:
            _cancelled = True
            # Signal the worker thread to stop cooperatively
            cancel_event.set()
            # Attempt to cancel the future (best-effort; won't stop a running thread)
            task.cancel()
            raise  # Re-raise so the caller's CancelledError handler runs
        finally:
            if _cancelled:
                # Wait for the worker thread with a generous timeout.
                # The cancel_event will cause runners to bail out at their next
                # check-point (every MD step or optimization step).
                with contextlib.suppress(
                    asyncio.TimeoutError, asyncio.CancelledError, Exception
                ):
                    await asyncio.wait_for(task, timeout=30.0)
            else:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    def run_batch(
        self,
        files: list[Path],
        progress_callback: ProgressCallback | None = None,
        log_fn: Any | None = None,
        started_at: float | None = None,
        input_root: Path | None = None,
    ) -> dict[str, Any]:
        """Run batch calculation on multiple structure files.

        Args:
            files: List of structure file paths.
            progress_callback: Optional callback for progress events.
            log_fn: Optional callback receiving live log messages.
            started_at: Monotonic timestamp when the user requested the run.
            input_root: Directory that per-structure output directories mirror
                (default: deepest common parent of ``files``).

        Returns:
            Batch summary dictionary.
        """
        with self.output_directory_claim():
            return self._run_batch_claimed(
                files,
                progress_callback=progress_callback,
                log_fn=log_fn,
                started_at=started_at,
                input_root=input_root,
            )

    #: Calculator options that only affect resources, not results; they may
    #: change between a batch and its resume.
    _BATCH_RESOURCE_KEYS: ClassVar[frozenset[str]] = frozenset(
        {"torch_num_threads", "gpu_memory_growth", "gpu_memory_limit_mb"}
    )

    def _batch_run_identity(self) -> dict[str, Any]:
        calc_opts = {
            key: value
            for key, value in self._effective_calculator_options().items()
            if key not in self._BATCH_RESOURCE_KEYS
        }
        from mliport.model_record import hash_model_path  # noqa: PLC0415

        model = Path(self.config.model_path).expanduser()
        # A local checkpoint (file or directory) is identified by content, so
        # replacing the weights behind the same path is detected on resume.
        # A named foundation model resolved by the backend has no local path
        # to hash and is recorded by name only.
        if model.exists():
            model_id = str(model.resolve())
            model_sha256 = hash_model_path(model, error_class=ValueError)
        else:
            model_id = str(model)
            model_sha256 = None
        return {
            "model_type": self.config.model_type,
            "model_path": model_id,
            "model_sha256": model_sha256,
            "task": self.config.task,
            "inference_mode": self.config.inference_mode,
            "calculator_options": calc_opts,
        }

    def _run_batch_claimed(
        self,
        files: list[Path],
        *,
        progress_callback: ProgressCallback | None,
        log_fn: Any | None,
        started_at: float | None,
        input_root: Path | None = None,
    ) -> dict[str, Any]:
        from mliport.runners.batch import BatchRunner  # noqa: PLC0415

        timing = RunTiming(
            started_at=time.perf_counter() if started_at is None else started_at
        )
        with LiveRunLogger(
            self.run_log_path, callback=log_fn, append=self.config.resume
        ) as run_logger:
            run_logger(f"Output directory: {self.output_dir.resolve()}")
            run_logger(f"Live log: {self.run_log_path}")
            run_logger(f"Follow live output: {follow_log_command(self.run_log_path)}")
            run_logger(
                f"Loading {self.config.model_type.upper()} model on "
                f"{self.config.device}: {self.config.model_path}"
            )
            if progress_callback is not None:
                progress_callback(
                    ProgressEvent(
                        phase="loading_model",
                        message="Loading model for batch calculation...",
                    )
                )

            calculator = self._create_calculator()
            calculator.get_calculator()
            timing.mark_compute_started()

            opts = self._effective_run_options()
            sub_calc_type = opts.get("sub_calc_type", "sp")
            opt_keys = ("optimizer", "fmax", "max_steps", "cell_opt", "fix_symmetry")
            sub_kwargs: dict[str, Any] = {}
            if sub_calc_type == "opt":
                # Same single-source defaults as a standalone `opt` run.
                sub_kwargs = {
                    key: opts.get(key, BUILTIN_DEFAULTS["opt"][key]) for key in opt_keys
                }
                run_logger(
                    "Batch optimization: "
                    + ", ".join(f"{k}={v}" for k, v in sub_kwargs.items())
                )
            else:
                given = sorted(key for key in opt_keys if key in opts)
                if given:
                    raise ValueError(
                        f"Optimization options {given} only apply to batch "
                        "--calc-type opt; refusing to ignore them."
                    )
            if self.config.resume:
                run_logger("Resuming batch: finished structures will be reused.")
            runner = BatchRunner(
                calculator,
                calc_type=sub_calc_type,
                output_dir=self.config.output_dir,
                parallel=opts.get("parallel", False),
                max_workers=opts.get("max_workers", 1),
                verbose=False,
                job_name=self.config.job_name,
                write_forces=self.config.settings.get("write_forces", True),
                write_stress=self.config.settings.get("write_stress", True),
                write_json=self.config.settings.get("write_json", True),
                charge=opts.get("charge"),
                spin=opts.get("spin"),
                progress_callback=progress_callback,
                log_fn=run_logger,
                resume=self.config.resume,
                run_identity=self._batch_run_identity(),
                **sub_kwargs,
            )
            try:
                summary = runner.run_from_files(files, input_root=input_root)
            except Exception as exc:
                run_logger(f"Batch calculation failed: {exc}", "error")
                raise

            timing.mark_compute_finished()
            timing_values = timing.finish()
            summary["timing"] = timing_values
            append_timing_to_outputs(self.output_dir, timing_values)
            for line in timing_log_lines(timing_values):
                run_logger(line)
            if progress_callback is not None:
                progress_callback(
                    ProgressEvent(
                        phase="done",
                        message="Batch calculation complete",
                        extra={"timing": timing_values},
                    )
                )
            return summary

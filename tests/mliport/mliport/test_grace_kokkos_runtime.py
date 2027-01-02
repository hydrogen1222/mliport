"""§5.4 GRACE_RUNTIME=kokkos adapter, option and provenance tests."""

from __future__ import annotations

import importlib.metadata
import os
import sys
import types
from typing import ClassVar

import pytest

from mliport.calculators.grace_calc import GRACECalculatorWrapper


def _fake_runtime(monkeypatch, *, backend_info=None, result_energy=-1.0):
    from ase.calculators.calculator import Calculator

    created = []

    class FakeGraceRuntimeCalculator(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

        def __init__(self, model, **kwargs):
            super().__init__()
            self.init_kwargs = kwargs
            self.model = model
            self.results = {}
            self.backend_info = dict(
                backend_info
                or {
                    "device": "cpu",
                    "platform": "cpu",
                    "arch": None,
                    "cc": None,
                    "native": None,
                    "fallback": None,
                    "store": None,
                }
            )
            self.backend = "cpu"
            created.append(self)

        def calculate(self, atoms=None, properties=None, system_changes=None):
            n = len(atoms)
            self.results = {
                "energy": float(result_energy),
                "forces": [[0.0, 0.0, 0.0]] * n,
                "stress": [0.0] * 6,
            }

    module = types.ModuleType("grace_runtime")
    module.GRACERuntimeCalculator = FakeGraceRuntimeCalculator
    monkeypatch.setitem(sys.modules, "grace_runtime", module)
    monkeypatch.setattr(GRACECalculatorWrapper, "_apply_device_env", lambda self: None)
    # A TensorFlow import must never be needed by the kokkos path.
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    return created


def _npz(tmp_path):
    path = tmp_path / "model-kokkos.npz"
    path.write_bytes(b"fake npz")
    return path


def _saved_model_dir(tmp_path):
    path = tmp_path / "saved-model"
    path.mkdir()
    return path


def test_kokkos_maps_options_and_sets_strict_without_tensorflow(tmp_path, monkeypatch):
    created = _fake_runtime(monkeypatch)
    monkeypatch.delenv("GRACE_RUNTIME_STRICT", raising=False)
    wrapper = GRACECalculatorWrapper(
        _npz(tmp_path),
        device="cpu",
        task="bulk",
        cpu_threads=3,
        neighbor_skin=1.25,
        grace_runtime="kokkos",
    )
    calc = wrapper.get_calculator()
    assert os.environ["GRACE_RUNTIME_STRICT"] == "1"
    assert created[-1] is calc
    assert calc.init_kwargs == {
        "skin": 1.25,
        "num_threads": 3,
        "device": "cpu",
    }
    info = wrapper.info()
    assert info["grace_runtime"] == "kokkos"
    assert info["model_precision"] == ["float32"]
    assert "tensorflow" not in [
        key.lower() for key in info.get("framework_versions", {})
    ]
    assert info["grace_backend_info"]["platform"] == "cpu"
    assert info["neighbor_skin_angstrom"] == 1.25


def test_kokkos_default_skin_is_upstream_half_angstrom(tmp_path, monkeypatch):
    _fake_runtime(monkeypatch)
    wrapper = GRACECalculatorWrapper(
        _npz(tmp_path), device="cpu", grace_runtime="kokkos"
    )
    calc = wrapper.get_calculator()
    assert calc.init_kwargs["skin"] == 0.5
    tf_wrapper = GRACECalculatorWrapper(
        _saved_model_dir(tmp_path), device="cpu", grace_runtime="tensorflow"
    )
    assert tf_wrapper._neighbor_skin == 1.5


@pytest.mark.parametrize(
    "option,value",
    [
        ("neighbor_cache", True),
        ("neighbor_cache", False),
        ("gpu_memory_growth", True),
        ("gpu_memory_limit_mb", 1024),
    ],
)
def test_kokkos_refuses_tensorflow_only_options(tmp_path, monkeypatch, option, value):
    _fake_runtime(monkeypatch)
    with pytest.raises(ValueError, match=f"{option} is TensorFlow-only"):
        GRACECalculatorWrapper(
            _npz(tmp_path),
            device="cpu",
            grace_runtime="kokkos",
            **{option: value},
        )


def test_model_path_shape_mismatch_names_both_formats(tmp_path, monkeypatch):
    _fake_runtime(monkeypatch)
    npz = _npz(tmp_path)
    directory = _saved_model_dir(tmp_path)
    with pytest.raises(ValueError, match=r"kokkos.*npz.*tensorflow.*SavedModel"):
        GRACECalculatorWrapper(directory, device="cpu", grace_runtime="kokkos")
    with pytest.raises(ValueError, match=r"tensorflow.*SavedModel.*kokkos.*npz"):
        GRACECalculatorWrapper(npz, device="cpu", grace_runtime="tensorflow")


@pytest.mark.parametrize(
    "backend_info",
    [
        {
            "device": "cuda:0",
            "platform": "cuda",
            "arch": "sm70",
            "cc": "7.0",
            "native": True,
            "fallback": "ptx",
            "store": None,
        },
        {
            "device": "cpu",
            "platform": "cpu",
            "arch": None,
            "cc": None,
            "native": None,
            "fallback": "the GPU failed to start",
            "store": None,
        },
    ],
)
def test_kokkos_refuses_any_runtime_fallback(tmp_path, monkeypatch, backend_info):
    _fake_runtime(monkeypatch, backend_info=backend_info)
    wrapper = GRACECalculatorWrapper(
        _npz(tmp_path), device="cuda:0", grace_runtime="kokkos"
    )
    with pytest.raises(RuntimeError, match="forbids CPU and PTX fallback"):
        wrapper.get_calculator()
    assert wrapper._calculator is None


def test_kokkos_passes_explicit_gpu_device(tmp_path, monkeypatch):
    _fake_runtime(
        monkeypatch,
        backend_info={
            "device": "cuda:0",
            "platform": "cuda",
            "arch": "sm70",
            "cc": "7.0",
            "native": True,
            "fallback": None,
            "store": None,
        },
    )
    wrapper = GRACECalculatorWrapper(
        _npz(tmp_path), device="cuda:0", grace_runtime="kokkos"
    )
    wrapper.get_calculator()
    assert wrapper._calculator.init_kwargs["device"] == "cuda:0"


def test_resolver_refuses_explicit_tf_only_options_for_kokkos(tmp_path):
    from mliport.config.resolver import resolve_config

    npz = _npz(tmp_path)
    base = {
        "model_type": "grace",
        "model_path": str(npz),
        "task": "bulk",
        "grace_runtime": "kokkos",
    }
    resolved = resolve_config(calc_type="sp", cli=base)
    assert resolved.calculator_options["grace_runtime"] == "kokkos"
    assert "neighbor_cache" not in resolved.calculator_options
    for key, value in (
        ("neighbor_cache", False),
        ("gpu_memory_growth", False),
        ("gpu_memory_limit_mb", 512),
    ):
        with pytest.raises(ValueError, match="TensorFlow-only"):
            resolve_config(
                calc_type="sp",
                cli={**base, key: value},
            )


def test_grace_runtime_provenance_uses_grace_runtime_not_tensorflow(tmp_path):
    from mliport.model_record import framework_distributions

    assert framework_distributions("grace", str(_npz(tmp_path))) == (
        "grace-runtime",
        "grace-runtime-cuda12",
    )
    assert framework_distributions("grace", str(_saved_model_dir(tmp_path))) == (
        "tensorflow",
    )


def test_grace_runtime_is_wired_through_every_entry_point():
    from mliport import api, queue
    from mliport.backend_selection import CALCULATOR_OPTION_KEYS
    from mliport.config.schema import get_schema

    assert "grace_runtime" in CALCULATOR_OPTION_KEYS["grace"]
    spec = get_schema().resolve("grace_runtime")
    assert spec is not None and spec.choices == ("tensorflow", "kokkos")
    assert queue._OPT_FLAGS["grace_runtime"] == ("--grace-runtime",)
    for function in (
        api.run_single_point,
        api.run_optimization,
        api.run_md,
        api.run_neb,
        api.run_confsearch,
        api.calculate_energy,
    ):
        assert "grace_runtime" in function.__code__.co_varnames
    # Importlib metadata monkeypatch not needed; just prove module function exists.
    assert callable(GRACECalculatorWrapper._kokkos_framework_versions)
    assert importlib.metadata is not None

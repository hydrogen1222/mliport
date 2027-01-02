"""§5.8 HyFF backend tests (family gate, neutral singlet, fast parity, wiring)."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from typing import ClassVar

import pytest

from mliport.calculators.hyff_calc import HyFFCalculatorWrapper

torch = pytest.importorskip("torch")
ase = pytest.importorskip("ase")


def _checkpoint(tmp_path, config=None, name="mat-flash"):
    weights = tmp_path / f"{name}.safetensors"
    weights.write_bytes(b"fake safetensors")
    if config is None:
        config = {
            "format": "hyff-weights",
            "model_id": "hyff-v15-flash",
            "model_config": {"switch": "c2", "max_z": 94},
        }
    (tmp_path / f"{name}.json").write_text(json.dumps(config), encoding="utf-8")
    return weights


def _install_fake_hyff(monkeypatch, *, fast_energy_offset=0.0, record=None):
    from ase.calculators.calculator import Calculator

    class FakeHyFFCalculator(Calculator):
        implemented_properties: ClassVar[list[str]] = [
            "energy",
            "forces",
            "stress",
        ]

        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = dict(kwargs)
            if record is not None:
                record.append(dict(kwargs))
            self.results = {}

        def calculate(self, atoms=None, properties=None, system_changes=None):
            n = len(atoms)
            energy = -0.5 * n
            if self.kwargs.get("engine") == "fast":
                energy += fast_energy_offset
            self.results = {
                "energy": energy,
                "forces": [[0.0, 0.0, 0.0]] * n,
                "stress": [0.0] * 6,
            }

    module = types.ModuleType("hyff.calculator")
    module.HyFFCalculator = FakeHyFFCalculator
    package = types.ModuleType("hyff")
    monkeypatch.setitem(sys.modules, "hyff", package)
    monkeypatch.setitem(sys.modules, "hyff.calculator", module)
    monkeypatch.setattr(HyFFCalculatorWrapper, "_apply_device_env", lambda self: None)
    return record if record is not None else []


def test_checkpoint_requires_safetensors_and_sibling_json(tmp_path, monkeypatch):
    _install_fake_hyff(monkeypatch)
    missing_json = tmp_path / "missing.safetensors"
    missing_json.write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="architecture JSON"):
        HyFFCalculatorWrapper(missing_json, device="cpu")
    wrong_suffix = tmp_path / "weights.bin"
    wrong_suffix.write_bytes(b"x")
    with pytest.raises(ValueError, match=r"\.safetensors"):
        HyFFCalculatorWrapper(wrong_suffix, device="cpu")


def test_molecular_models_refused_from_checkpoint_json(tmp_path, monkeypatch):
    _install_fake_hyff(monkeypatch)
    mol_pro = _checkpoint(
        tmp_path,
        {
            "model_id": "hyff-v15-pro",
            "model_config": {"long_range_mode": "charge_equilibration"},
        },
        name="renamed-materials-looking-name",
    )
    with pytest.raises(ValueError, match="molecular model"):
        HyFFCalculatorWrapper(mol_pro, device="cpu")
    mol_flash = _checkpoint(
        tmp_path,
        {
            "model_id": "hyff-v15-flash",
            "model_config": {"max_z": 118, "pair_cutoff": 3.2},
        },
        name="mat-flash-finetuned",
    )
    with pytest.raises(ValueError, match="molecular model"):
        HyFFCalculatorWrapper(mol_flash, device="cpu")
    gen1 = _checkpoint(
        tmp_path,
        {"model_id": "hyff-efm", "model_config": {}},
        name="mat-pro",
    )
    with pytest.raises(ValueError, match="outside the supported"):
        HyFFCalculatorWrapper(gen1, device="cpu")


def test_eager_loads_both_files_and_records_both_hashes(tmp_path, monkeypatch):
    model = _checkpoint(tmp_path)
    recorded = []
    _install_fake_hyff(monkeypatch, record=recorded)
    wrapper = HyFFCalculatorWrapper(model, device="cpu", hyff_engine="eager")
    calc = wrapper.get_calculator()
    assert recorded[0]["weights"] == str(model.resolve())
    assert recorded[0]["engine"] == "eager"
    assert recorded[0]["charge"] == 0
    assert recorded[0]["multiplicity"] == 1
    assert "precision" not in recorded[0]
    atoms = ase.Atoms("Cu2", positions=[[0, 0, 0], [1.5, 0, 0]], cell=[10, 10, 10])
    atoms.calc = calc
    assert atoms.get_potential_energy() == pytest.approx(-1.0)
    info = wrapper.info()
    assert info["model_type"] == "hyff"
    assert info["hyff_engine"] == "eager"
    assert info["dtype_effective"] == "float32"
    assert (
        info["hyff_json_sha256"]
        == hashlib.sha256(model.with_suffix(".json").read_bytes()).hexdigest()
    )
    assert info["weights_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert info["charge_spin"] == [0, 1]
    assert info["hyff_model_family"] == "mat-flash"


def test_neutral_singlet_refusals_and_spin_scrubbing(tmp_path, monkeypatch):
    model = _checkpoint(tmp_path)
    _install_fake_hyff(monkeypatch)
    wrapper = HyFFCalculatorWrapper(model, device="cpu")
    calc = wrapper.get_calculator()
    atoms = ase.Atoms("Cu2", positions=[[0, 0, 0], [1.5, 0, 0]], cell=[10, 10, 10])
    atoms.calc = calc
    atoms.info["charge"] = 1
    with pytest.raises(ValueError, match="non-neutral charge"):
        atoms.get_potential_energy()
    del atoms.info["charge"]
    atoms.info["spin"] = 2
    with pytest.raises(ValueError, match="non-singlet"):
        atoms.get_potential_energy()
    atoms.info["spin"] = 1
    assert atoms.get_potential_energy() == pytest.approx(-1.0)
    assert atoms.info["charge"] == 0
    assert atoms.info["multiplicity"] == 1
    assert "spin" not in atoms.info


def test_fast_engine_requires_cuda_and_parity_gate(tmp_path, monkeypatch):
    model = _checkpoint(tmp_path)
    recorded = []
    _install_fake_hyff(monkeypatch, record=recorded)
    with pytest.raises(ValueError, match="needs a CUDA device"):
        HyFFCalculatorWrapper(model, device="cpu", hyff_engine="fast")
    wrapper = HyFFCalculatorWrapper(model, device="cuda:0", hyff_engine="fast")
    calc = wrapper.get_calculator()
    assert any(item.get("engine") == "fast" for item in recorded)
    fast_kwargs = next(item for item in recorded if item.get("engine") == "fast")
    assert fast_kwargs["precision"] == "fp32"
    atoms = ase.Atoms("Cu2", positions=[[0, 0, 0], [1.5, 0, 0]], cell=[10, 10, 10])
    atoms.calc = calc
    assert atoms.get_potential_energy() == pytest.approx(-1.0)
    info = wrapper.info()
    assert info["hyff_fast_parity"]["passed"] is True
    assert info["hyff_fast_parity"]["energy_delta_eV_per_atom"] == 0.0


def test_fast_engine_parity_failure_refuses_run(tmp_path, monkeypatch):
    model = _checkpoint(tmp_path)
    _install_fake_hyff(monkeypatch, fast_energy_offset=1.0e-2)
    wrapper = HyFFCalculatorWrapper(model, device="cuda:0", hyff_engine="fast")
    atoms = ase.Atoms("Cu2", positions=[[0, 0, 0], [1.5, 0, 0]], cell=[10, 10, 10])
    atoms.calc = wrapper.get_calculator()
    with pytest.raises(RuntimeError, match="parity check failed"):
        atoms.get_potential_energy()


def test_d3_is_pbe_only_for_hyff():
    from mliport.calculators.dispersion import normalize_d3_options

    assert normalize_d3_options("hyff", "bulk", d3=True) == {
        "xc": "pbe",
        "damping": "bj",
    }
    with pytest.raises(ValueError, match="only with d3_xc='pbe'"):
        normalize_d3_options("hyff", "bulk", d3=True, d3_xc="rpbe")


def test_resolver_batch_forces_eager_and_fast_refuses_npt_and_cell_opt(tmp_path):
    from mliport.config.resolver import resolve_config

    model = _checkpoint(tmp_path)
    base = {"model_type": "hyff", "model_path": str(model), "task": "bulk"}
    batch = resolve_config(
        calc_type="batch",
        cli={**base, "hyff_engine": "fast"},
    )
    assert batch.calculator_options["hyff_engine"] == "eager"
    with pytest.raises(ValueError, match="refused for NPT"):
        resolve_config(
            calc_type="md",
            cli={**base, "hyff_engine": "fast", "ensemble": "NPT"},
        )
    with pytest.raises(ValueError, match="cell optimisation"):
        resolve_config(
            calc_type="opt",
            cli={**base, "hyff_engine": "fast", "cell_opt": True},
        )


def test_hyff_option_wiring_and_installer_shared_env():
    from mliport import api, queue
    from mliport.backend_selection import (
        CALCULATOR_OPTION_KEYS,
        PROCESS_ISOLATED_BACKENDS,
        SUPPORTED_BACKENDS,
        TORCH_BACKENDS,
    )
    from mliport.config.schema import get_schema
    from mliport.install.compatibility import BACKENDS, backends_for_venv

    assert "hyff" in SUPPORTED_BACKENDS
    assert "hyff" in TORCH_BACKENDS
    assert "hyff" in PROCESS_ISOLATED_BACKENDS
    assert "hyff_engine" in CALCULATOR_OPTION_KEYS["hyff"]
    spec = get_schema().resolve("model_type")
    assert "hyff" in spec.choices
    engine_spec = get_schema().resolve("hyff_engine")
    assert engine_spec is not None and engine_spec.choices == ("eager", "fast")
    assert queue._OPT_FLAGS["hyff_engine"] == ("--hyff-engine",)
    owners = backends_for_venv(".venv-mace")
    assert {owner.engine for owner in owners} == {"mace", "hyff"}
    assert BACKENDS["hyff"].venv_name == ".venv-mace"
    assert "30df54464935dd02e90e17560634560b58b04285" in BACKENDS["hyff"].requirement
    assert "#subdirectory=AI4Science/hyff" in BACKENDS["hyff"].requirement
    for function in (
        api.run_single_point,
        api.run_optimization,
        api.run_md,
        api.run_neb,
        api.run_confsearch,
    ):
        assert "hyff_engine" in function.__code__.co_varnames

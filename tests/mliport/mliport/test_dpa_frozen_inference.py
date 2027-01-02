"""§5.3 DPA_INFERENCE=frozen cache, parity and identity tests."""

from __future__ import annotations

import json
import sys
import types
from typing import ClassVar

import numpy as np
import pytest

from mliport.calculators.dpa_calc import DPACalculatorWrapper

torch = pytest.importorskip("torch")
ase = pytest.importorskip("ase")


def _make_checkpoint(tmp_path, *, descriptor_type: str = "dpa4"):
    weight = torch.tensor([[1.25, -2.5]], dtype=torch.float64)
    definition = {"type": descriptor_type, "descriptor": {"type": descriptor_type}}
    state = {
        "model.Default.weight": weight.clone(),
        "_extra_state": {"model_params": definition},
    }
    path = tmp_path / "model.pt"
    torch.save({"model": state}, path)
    return path, weight


def _install_fake_deepmd(monkeypatch, *, weight, frozen_energy_offset=0.0):
    created = []

    from ase.calculators.calculator import Calculator

    class FakeDP(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

        def __init__(self, model, **_kwargs):
            super().__init__()
            self.model = str(model)
            self.is_frozen = str(model).endswith(".pt2")
            self.results = {}
            self.atoms = None
            if not self.is_frozen and _kwargs.get("freeze"):
                target = (
                    __import__("pathlib")
                    .Path(self.model)
                    .with_name(
                        __import__("pathlib").Path(self.model).stem + "-ase_single.pt2"
                    )
                )
                target.write_bytes(b"fake-pt2")
            layer = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
            layer.weight.data[:] = weight
            self.dp = types.SimpleNamespace(
                deep_eval=types.SimpleNamespace(_dpmodel=layer)
            )
            created.append(self)

        def calculate(self, atoms=None, properties=None, system_changes=None):
            n = len(atoms)
            energy = -0.5 * n
            forces = torch.zeros((n, 3), dtype=torch.float64)
            if self.is_frozen:
                energy += frozen_energy_offset
                forces[:, 0] += frozen_energy_offset
            self.results = {
                "energy": float(energy),
                "forces": forces.numpy(),
                "stress": np.zeros(6),
            }

        def close(self):
            pass

    module = types.ModuleType("deepmd.calculator")
    module.DP = FakeDP
    parent = types.ModuleType("deepmd")
    monkeypatch.setitem(sys.modules, "deepmd", parent)
    monkeypatch.setitem(sys.modules, "deepmd.calculator", module)
    monkeypatch.setattr(DPACalculatorWrapper, "_apply_device_env", lambda self: None)
    monkeypatch.setattr(
        "mliport.calculators.dpa_calc.installed_deepmd_version", lambda: "3.2.1"
    )
    return created


def _atoms():
    atoms = ase.Atoms("Cu2", positions=[[0, 0, 0], [1.5, 0, 0]], cell=[10, 10, 10])
    atoms.pbc = True
    return atoms


def test_frozen_first_export_parity_and_cache_hit(tmp_path, monkeypatch):
    model, weight = _make_checkpoint(tmp_path)
    cache_home = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    monkeypatch.delenv("DP_TRITON_INFER", raising=False)
    monkeypatch.delenv("DP_CUDA_INFER", raising=False)
    created = _install_fake_deepmd(monkeypatch, weight=weight)

    wrapper = DPACalculatorWrapper(model, device="cpu", dpa_inference="frozen")
    calc = wrapper.get_calculator()
    assert __import__("os").environ["DP_TF32_INFER"] == "0"
    assert __import__("os").environ["DP_AMP_INFER"] == "0"
    atoms = _atoms()
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    assert energy == pytest.approx(-1.0)
    assert forces.shape == (2, 3)
    info = wrapper.info()
    assert info["dpa_inference"] == "frozen"
    assert info["dpa_frozen_cache_hit"] is False
    assert info["dpa_frozen_parity"]["passed"] is True
    assert info["dpa_frozen_parity"]["energy_delta_eV_per_atom"] == pytest.approx(0.0)
    assert info["dpa_frozen_archive_sha256"]
    assert info["dpa_inference_env"] == {
        "DP_TF32_INFER": "0",
        "DP_AMP_INFER": "0",
        "DP_TRITON_INFER": "0",
        "DP_CUDA_INFER": "0",
    }
    cache_dir = cache_home / "mliport" / "dpa-frozen" / info["dpa_frozen_cache_key"]
    assert (cache_dir / "manifest.json").is_file()
    assert (cache_dir / "model-ase_single.pt2").is_file()
    # Never write beside the checkpoint.
    assert list(tmp_path.glob("*.pt2")) == []
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    assert manifest["parity"]["passed"] is True
    assert manifest["archive_sha256"] == info["dpa_frozen_archive_sha256"]

    # A second wrapper hits the cache without exporting again.
    before = len([item for item in created if item.is_frozen])
    wrapper2 = DPACalculatorWrapper(model, device="cpu", dpa_inference="frozen")
    calc2 = wrapper2.get_calculator()
    info2 = wrapper2.info()
    assert info2["dpa_frozen_cache_hit"] is True
    assert info2["dpa_frozen_archive_sha256"] == info["dpa_frozen_archive_sha256"]
    atoms2 = _atoms()
    atoms2.calc = calc2
    assert atoms2.get_potential_energy() == pytest.approx(energy)
    assert len([item for item in created if item.is_frozen]) >= before


def test_first_export_run_computes_each_structure_once(tmp_path, monkeypatch):
    """Energy, forces and stress of one structure are one evaluation."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    path, weight = _make_checkpoint(tmp_path)
    created = _install_fake_deepmd(monkeypatch, weight=weight)
    wrapper = DPACalculatorWrapper(path, device="cpu", dpa_inference="frozen")
    atoms = _atoms()
    atoms.calc = wrapper.get_calculator()
    atoms.get_potential_energy()  # exports and checks parity
    frozen = created[-1]
    calls = []
    calculate = frozen.calculate
    monkeypatch.setattr(
        frozen,
        "calculate",
        lambda *args, **kwargs: (calls.append(1), calculate(*args, **kwargs)),
    )

    for shift in (0.1, 0.2):
        atoms.positions[0, 0] = shift
        atoms.get_potential_energy()
        atoms.get_forces()
        atoms.get_stress()

    assert len(calls) == 2


def test_frozen_parity_failure_refuses_run_and_leaves_no_cache(tmp_path, monkeypatch):
    model, weight = _make_checkpoint(tmp_path)
    cache_home = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    _install_fake_deepmd(monkeypatch, weight=weight, frozen_energy_offset=1.0e-3)
    wrapper = DPACalculatorWrapper(model, device="cpu", dpa_inference="frozen")
    atoms = _atoms()
    atoms.calc = wrapper.get_calculator()
    with pytest.raises(RuntimeError, match="parity check failed"):
        atoms.get_potential_energy()
    assert not list(cache_home.rglob("*.pt2"))
    assert not list(cache_home.rglob("manifest.json"))


def test_frozen_refuses_pt2_path_unknown_mode_legacy_and_unsupported_descriptor(
    tmp_path, monkeypatch
):
    model, weight = _make_checkpoint(tmp_path)
    _install_fake_deepmd(monkeypatch, weight=weight)
    archive = tmp_path / "user.pt2"
    archive.write_bytes(b"x")
    with pytest.raises(ValueError, match="user-supplied .pt2"):
        DPACalculatorWrapper(archive, device="cpu", dpa_inference="frozen")
    with pytest.raises(ValueError, match="Invalid DPA inference mode"):
        DPACalculatorWrapper(model, device="cpu", dpa_inference="auto")
    with pytest.raises(ValueError, match="legacy"):
        DPACalculatorWrapper(
            model, device="cpu", dpa_runtime="legacy", dpa_inference="frozen"
        )

    (tmp_path / "unsupported").mkdir()
    unsupported, weight2 = _make_checkpoint(
        tmp_path / "unsupported", descriptor_type="sezm"
    )
    _install_fake_deepmd(monkeypatch, weight=weight2)
    wrapper = DPACalculatorWrapper(unsupported, device="cpu", dpa_inference="frozen")
    with pytest.raises(ValueError, match="DPA4"):
        wrapper.get_calculator()


def test_frozen_refuses_triton_3_and_records_env(tmp_path, monkeypatch):
    model, weight = _make_checkpoint(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    _install_fake_deepmd(monkeypatch, weight=weight)
    monkeypatch.setenv("DP_TRITON_INFER", "3")
    wrapper = DPACalculatorWrapper(model, device="cpu", dpa_inference="frozen")
    with pytest.raises(ValueError, match="DP_TRITON_INFER=3"):
        wrapper.get_calculator()


def test_dpa_inference_is_wired_through_every_entry_point():
    from mliport import api, queue
    from mliport.backend_selection import CALCULATOR_OPTION_KEYS
    from mliport.config.defaults import BUILTIN_DEFAULTS
    from mliport.config.schema import get_schema

    assert "dpa_inference" in CALCULATOR_OPTION_KEYS["dpa"]
    spec = get_schema().resolve("dpa_inference")
    assert spec is not None and spec.choices == ("eager", "frozen")
    assert BUILTIN_DEFAULTS["calculator.dpa"]["dpa_inference"] == "eager"
    assert queue._OPT_FLAGS["dpa_inference"] == ("--dpa-inference",)
    for function in (
        api.run_single_point,
        api.run_optimization,
        api.run_md,
        api.run_neb,
        api.run_confsearch,
        api.calculate_energy,
    ):
        assert "dpa_inference" in function.__code__.co_varnames

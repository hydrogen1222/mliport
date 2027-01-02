"""§5.7 SevenNet backend tests (option wiring, HEAD/modal, D3 rules)."""

from __future__ import annotations

import sys
import types
from typing import ClassVar

import pytest

from mliport.calculators.sevennet_calc import SevenNetCalculatorWrapper

torch = pytest.importorskip("torch")
ase = pytest.importorskip("ase")


def _checkpoint(tmp_path, modal_map=None):
    path = tmp_path / "checkpoint_sevennet.pth"
    config = {"_modal_map": modal_map} if modal_map is not None else {"cutoff": 5.0}
    torch.save({"config": config, "model_state_dict": {}}, path)
    return path


def _install_fake_sevenn(monkeypatch, *, energy_offset=0.0, record=None):
    from ase.calculators.calculator import Calculator

    class FakeSevenNetCalculator(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

        def __init__(self, **kwargs):
            super().__init__()
            if record is not None:
                record.update(kwargs)
            self.cutoff = 5.0
            self.model = torch.nn.Linear(2, 1, bias=False, dtype=torch.float32)
            self.results = {}

        def calculate(self, atoms=None, properties=None, system_changes=None):
            n = len(atoms)
            self.results = {
                "energy": -0.5 * n + energy_offset,
                "forces": [[0.0, 0.0, 0.0]] * n,
                "stress": [0.0] * 6,
            }

    module = types.ModuleType("sevenn.calculator")
    module.SevenNetCalculator = FakeSevenNetCalculator
    package = types.ModuleType("sevenn")
    monkeypatch.setitem(sys.modules, "sevenn", package)
    monkeypatch.setitem(sys.modules, "sevenn.calculator", module)


def _atoms():
    atoms = ase.Atoms("Cu2", positions=[[0, 0, 0], [1.5, 0, 0]], cell=[10, 10, 10])
    atoms.pbc = True
    return atoms


def test_single_task_checkpoint_forbids_head_and_runs(tmp_path, monkeypatch):
    model = _checkpoint(tmp_path)
    recorded = {}
    _install_fake_sevenn(monkeypatch, record=recorded)
    wrapper = SevenNetCalculatorWrapper(model, device="cpu", task="bulk")
    calc = wrapper.get_calculator()
    assert recorded["model"] == str(model.resolve())
    assert recorded["file_type"] == "checkpoint"
    assert recorded["device"] == "cpu"
    assert "modal" not in recorded
    atoms = _atoms()
    atoms.calc = calc
    assert atoms.get_potential_energy() == pytest.approx(-1.0)
    info = wrapper.info()
    assert info["model_type"] == "sevennet"
    assert info["dtype_effective"] == "float32"
    assert info["model_precision"] == ["float32"]
    assert info["available_tasks"] == []

    with pytest.raises(ValueError, match="single-task"):
        SevenNetCalculatorWrapper(model, device="cpu", head="mpa").get_calculator()


def test_multitask_requires_valid_head_listing_tasks(tmp_path, monkeypatch):
    model = _checkpoint(tmp_path, {"mpa": 0, "matpes_r2scan": 1})
    recorded = {}
    _install_fake_sevenn(monkeypatch, record=recorded)
    with pytest.raises(ValueError, match="multi-task") as excinfo:
        SevenNetCalculatorWrapper(model, device="cpu").get_calculator()
    assert "mpa" in str(excinfo.value) and "matpes_r2scan" in str(excinfo.value)
    with pytest.raises(ValueError, match="not present") as excinfo:
        SevenNetCalculatorWrapper(model, device="cpu", head="nope").get_calculator()
    assert "mpa" in str(excinfo.value)
    wrapper = SevenNetCalculatorWrapper(model, device="cpu", head="MPA")
    wrapper.get_calculator()
    assert recorded["modal"] == "mpa"
    info = wrapper.info()
    assert info["active_head"] == "mpa"
    assert info["available_tasks"] == ["mpa", "matpes_r2scan"]


def test_never_passes_keyword_to_upstream(tmp_path, monkeypatch):
    model = _checkpoint(tmp_path)
    recorded = {}
    _install_fake_sevenn(monkeypatch, record=recorded)
    SevenNetCalculatorWrapper(model, device="cpu").get_calculator()
    assert "/" in recorded["model"]
    assert recorded["model"] != "7net-omni"


def test_sevennet_d3_task_functionals(tmp_path):
    from mliport.calculators.dispersion import normalize_d3_options

    model = _checkpoint(
        tmp_path,
        {
            "mpa": 0,
            "omat24": 1,
            "matpes_pbe": 2,
            "oc22": 3,
            "oc20": 4,
            "pet_mad": 5,
            "matpes_r2scan": 6,
            "mp_r2scan": 7,
            "odac23": 8,
            "omol25_low": 9,
            "spice": 10,
        },
    )
    for head, xc in [
        ("mpa", "pbe"),
        ("omat24", "pbe"),
        ("matpes_pbe", "pbe"),
        ("oc22", "pbe"),
        ("oc20", "rpbe"),
        ("pet_mad", "pbesol"),
        ("matpes_r2scan", "r2scan"),
        ("mp_r2scan", "r2scan"),
    ]:
        settings = normalize_d3_options(
            "sevennet", "bulk", d3=True, head=head, d3_xc=xc, model_path=model
        )
        assert settings is not None and settings["xc"] == xc
        with pytest.raises(ValueError, match="d3_xc"):
            normalize_d3_options(
                "sevennet",
                "bulk",
                d3=True,
                head=head,
                d3_xc="pbe" if xc != "pbe" else "rpbe",
                model_path=model,
            )
    for head in ("odac23", "omol25_low", "spice"):
        with pytest.raises(ValueError, match=r"not allowed|not verified"):
            normalize_d3_options(
                "sevennet", "bulk", d3=True, head=head, model_path=model
            )
    # Single-task checkpoint follows the MACE rule.
    (tmp_path / "single").mkdir()
    single = _checkpoint(tmp_path / "single")
    assert normalize_d3_options(
        "sevennet", "bulk", d3=True, d3_xc="pbe", model_path=single
    )
    # Multi-task without a head is refused.
    with pytest.raises(ValueError, match="require --head"):
        normalize_d3_options("sevennet", "bulk", d3=True, model_path=model)


def test_sevennet_option_wiring_and_installer_shared_env():
    from mliport import api, queue
    from mliport.backend_selection import (
        CALCULATOR_OPTION_KEYS,
        SUPPORTED_BACKENDS,
        TORCH_BACKENDS,
    )
    from mliport.config.defaults import get_default
    from mliport.config.schema import get_schema
    from mliport.install.compatibility import BACKENDS, backends_for_venv

    assert "sevennet" in SUPPORTED_BACKENDS
    assert "sevennet" in TORCH_BACKENDS
    assert "head" in CALCULATOR_OPTION_KEYS["sevennet"]
    spec = get_schema().resolve("model_type")
    assert "sevennet" in spec.choices
    assert queue._OPT_FLAGS["head"] == ("--head",)
    assert get_default("sp", "head") is None
    owners = backends_for_venv(".venv")
    assert {owner.engine for owner in owners} == {"uma", "sevennet"}
    assert BACKENDS["sevennet"].venv_name == ".venv"
    assert BACKENDS["sevennet"].distribution == "sevenn"
    assert BACKENDS["sevennet"].version == "0.13.0"
    for function in (
        api.run_single_point,
        api.run_optimization,
        api.run_md,
        api.run_neb,
        api.run_confsearch,
    ):
        assert "head" in function.__code__.co_varnames

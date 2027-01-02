"""§5.9 ACCELERATOR=cueq optional extra guard and wiring tests."""

from __future__ import annotations

import sys
import types
from typing import ClassVar

import pytest

from mliport.calculators import cueq
from mliport.calculators.mace_calc import MACECalculatorWrapper

torch = pytest.importorskip("torch")


def test_missing_cueq_error_names_exact_constraints_command():
    hint = cueq.cueq_install_hint()
    assert "mliport-constraints.txt" in hint
    assert "cuequivariance==0.6.1" in hint
    assert "cuequivariance-torch==0.6.1" in hint
    assert "cuequivariance-ops-torch-cu12==0.6.1" in hint
    assert "Python 3.13" in hint
    assert "uv pip install --python" in hint


def test_missing_cueq_raises_import_error_for_mace_and_sevennet(tmp_path, monkeypatch):
    model = tmp_path / "model.model"
    model.write_bytes(b"stub")
    monkeypatch.setitem(sys.modules, "cuequivariance", None)
    wrapper = MACECalculatorWrapper(model, device="cpu", accelerator="cueq")
    with pytest.raises(ImportError, match=r"cuequivariance-ops-torch-cu12==0\.6\.1"):
        wrapper.get_calculator()

    from mliport.calculators.sevennet_calc import SevenNetCalculatorWrapper

    checkpoint = tmp_path / "model.pth"
    torch.save({"config": {"_modal_map": {}}}, checkpoint)
    seven = SevenNetCalculatorWrapper(checkpoint, device="cpu", accelerator="cueq")
    with pytest.raises(ImportError, match=r"mliport-constraints\.txt"):
        seven.get_calculator()


def _install_fake_cueq(monkeypatch, *, with_ops: bool):
    for name in ("cuequivariance", "cuequivariance_torch"):
        module = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(
        sys.modules,
        "cuequivariance_ops_torch",
        types.ModuleType("cuequivariance_ops_torch") if with_ops else None,
    )


def test_cuda_ops_failure_is_fatal_but_cpu_does_not_need_ops(monkeypatch):
    _install_fake_cueq(monkeypatch, with_ops=False)
    cueq.require_cueq("cpu")
    with pytest.raises(RuntimeError, match="failed to load"):
        cueq.require_cueq("cuda:0")
    _install_fake_cueq(monkeypatch, with_ops=True)
    cueq.require_cueq("cuda:0")


def test_mace_cueq_flag_reaches_upstream_calculator(tmp_path, monkeypatch):
    from ase.calculators.calculator import Calculator

    recorded = {}

    class FakeMACECalculator(Calculator):
        implemented_properties: ClassVar[list[str]] = ["energy", "forces", "stress"]

        def __init__(self, **kwargs):
            super().__init__()
            recorded.update(kwargs)
            self.models = [type("ScaleShiftMACE", (), {"heads": ["Default"]})()]
            self.available_heads = ["Default"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            self.results = {"energy": -1.0, "forces": [[0.0] * 3] * len(atoms)}

    calculators = types.ModuleType("mace.calculators")
    calculators.MACECalculator = FakeMACECalculator
    package = types.ModuleType("mace")
    monkeypatch.setitem(sys.modules, "mace", package)
    monkeypatch.setitem(sys.modules, "mace.calculators", calculators)
    monkeypatch.setattr(
        "mliport.calculators.mace_calc._is_neural_network_module",
        lambda _model: False,
    )
    _install_fake_cueq(monkeypatch, with_ops=True)
    model = tmp_path / "model.model"
    model.write_bytes(b"stub")
    wrapper = MACECalculatorWrapper(model, device="cuda:0", accelerator="cueq")
    wrapper.get_calculator()
    assert recorded["enable_cueq"] is True
    assert wrapper.info()["accelerator"] == "cueq"

    wrapper_none = MACECalculatorWrapper(model, device="cpu", accelerator="none")
    wrapper_none.get_calculator()
    assert recorded["enable_cueq"] is False


def test_accelerator_is_wired_through_entry_points():
    from mliport import api, queue
    from mliport.backend_selection import CALCULATOR_OPTION_KEYS
    from mliport.capabilities import IDENTITY_KEYS
    from mliport.config.schema import get_schema

    assert "accelerator" in CALCULATOR_OPTION_KEYS["mace"]
    assert "accelerator" in CALCULATOR_OPTION_KEYS["sevennet"]
    assert "accelerator" not in CALCULATOR_OPTION_KEYS["dpa"]
    spec = get_schema().resolve("accelerator")
    assert spec is not None and spec.choices == ("none", "cueq")
    assert queue._OPT_FLAGS["accelerator"] == ("--accelerator",)
    assert "accelerator" in IDENTITY_KEYS
    for function in (
        api.run_single_point,
        api.run_optimization,
        api.run_md,
        api.run_neb,
        api.run_confsearch,
        api.calculate_energy,
    ):
        assert "accelerator" in function.__code__.co_varnames

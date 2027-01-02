"""§5.1 shared-environment installer contract tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet

from mliport.install import compatibility, plan as plan_mod, venv_contract


def _shared_registry():
    from mliport.install.compatibility import ALL_BACKENDS, BACKENDS, BackendSpec

    mace = BACKENDS["mace"]
    hyff = BackendSpec(
        engine="hyff",
        label="HyFF",
        distribution="hyff",
        version="1.5.0",
        framework="torch",
        upstream_constraint="torch>=1.12",
        requires_python=SpecifierSet(">=3.11"),
        venv_name=".venv-mace",
        install_extra=("hyff-extra==2.0",),
        arch_profiles=mace.arch_profiles,
    )
    registry = dict(ALL_BACKENDS)
    registry["hyff"] = hyff
    return registry


@pytest.fixture()
def shared_env(monkeypatch):
    registry = _shared_registry()
    monkeypatch.setattr(compatibility, "ALL_BACKENDS", registry)
    monkeypatch.setattr(plan_mod, "ALL_BACKENDS", registry)
    monkeypatch.setattr(plan_mod, "_ENGINE_KEYS", set(registry))
    monkeypatch.setattr(venv_contract, "ALL_BACKENDS", registry)
    return registry


def _stages(plan):
    return [step.stage for step in plan.steps]


def test_shared_environment_emits_environment_steps_once(shared_env):
    from mliport.install.plan import generate_plan

    one = generate_plan(None, ["mace"], device="cpu", verify=False)
    both = generate_plan(None, ["mace", "hyff"], device="cpu", verify=False)
    assert _stages(both).count("venv") == 1
    assert _stages(both).count("constraints") == 1
    assert _stages(both).count("check") == 1
    assert _stages(both).count("inventory") == 1
    # The torch install step is shared, not emitted twice.
    torch_steps = [
        step
        for step in both.steps
        if step.stage == "pip" and any(a.startswith("torch==") for a in step.argv)
    ]
    assert len(torch_steps) == 1
    # Both engine package steps are present.
    pip_joined = [" ".join(step.argv) for step in both.steps if step.stage == "pip"]
    assert any("mace-torch==" in line for line in pip_joined)
    assert any("hyff==1.5.0" in line for line in pip_joined)
    # Constraints already include the uninstalled mate in a one-engine plan.
    one_constraints = next(
        step for step in one.steps if step.stage == "constraints"
    ).argv[-1]
    both_constraints = next(
        step for step in both.steps if step.stage == "constraints"
    ).argv[-1]
    assert "hyff==1.5.0" in one_constraints
    assert "hyff-extra==2.0" in one_constraints
    assert one_constraints == both_constraints
    # Every pip step of the shared environment points at the same constraints.
    for step in both.steps:
        if step.stage == "pip":
            idx = step.argv.index("--constraint")
            assert step.argv[idx + 1] == ".venv-mace/mliport-constraints.txt"


def test_python_versions_intersect_over_shared_environment(shared_env):
    assert compatibility.python_versions_for("mace") == ("3.11", "3.12", "3.13")
    assert compatibility.python_versions_for("hyff") == ("3.11", "3.12", "3.13")
    from mliport.install.plan import InstallPlanError, generate_plan

    with pytest.raises(InstallPlanError, match="requires-python"):
        generate_plan(None, ["mace"], python_version="3.10", device="cpu")


def test_clean_on_shared_environment_refuses_and_prints_rebuild_command(shared_env):
    from mliport.install.plan import InstallPlanError, generate_plan

    with pytest.raises(InstallPlanError) as excinfo:
        generate_plan(None, ["mace"], device="cpu", clean=True)
    message = str(excinfo.value)
    assert "--clean" in message
    assert "--engines mace hyff" in message
    # Explicitly rebuilding all owners is allowed.
    plan = generate_plan(None, ["mace", "hyff"], device="cpu", clean=True)
    assert _stages(plan).count("clean") == 1
    assert _stages(plan).count("venv") == 1


def test_shared_mates_are_not_foreign_packages_in_venv_contract(
    shared_env, tmp_path, monkeypatch
):
    backend = shared_env["mace"]
    mates = compatibility.environment_mates(backend)
    assert {item.engine for item in mates} == {"mace", "hyff"}
    package_probes, _frameworks = venv_contract._foreign_probes(backend)
    assert "mace" not in package_probes
    assert "hyff" not in package_probes
    assert "deepmd" in package_probes
    assert venv_contract.backend_for_venv(".venv-mace") == (
        shared_env["mace"],
        shared_env["hyff"],
    )


def test_windows_constraints_path_uses_primary_venv(shared_env, monkeypatch):
    from mliport.install.plan import generate_plan

    plan = generate_plan(None, ["mace", "hyff"], device="cpu", verify=False)
    constraints = next(step for step in plan.steps if step.stage == "constraints")
    assert constraints.argv[-2] == ".venv-mace/mliport-constraints.txt"
    assert all(step.venv_name == ".venv-mace" for step in plan.steps)


def test_shared_environment_validation_rejects_disagreement():
    from mliport.install.compatibility import BACKENDS, BackendSpec

    mace = BACKENDS["mace"]
    bad = BackendSpec(
        engine="badmate",
        label="Bad",
        distribution="bad",
        version="1.0",
        framework="torch",
        upstream_constraint="torch>=1",
        requires_python=SpecifierSet(">=3.9"),
        venv_name=".venv-mace",
        arch_profiles={
            "volta": next(iter(mace.arch_profiles.values())).__class__(
                framework_version="2.9.0"
            )
        },
    )
    registry = {"mace": mace, "badmate": bad}
    with pytest.raises(ValueError, match="shared environment"):
        compatibility.validate_shared_environments(registry)


def test_source_url_accepts_full_sha_with_subdirectory():
    from mliport.install.compatibility import BackendSpec

    sha = "30df54464935dd02e90e17560634560b58b04285"
    spec = BackendSpec(
        engine="hyff",
        label="HyFF",
        distribution="hyff",
        version="1.5.0",
        framework="torch",
        upstream_constraint="torch>=1",
        requires_python=SpecifierSet(">=3.11"),
        source_url=f"git+https://github.com/x/y.git@{sha}#subdirectory=AI4Science/hyff",
    )
    assert sha in spec.requirement
    with pytest.raises(ValueError):
        BackendSpec(
            engine="bad",
            label="Bad",
            distribution="bad",
            version="1.0",
            framework="torch",
            upstream_constraint="torch>=1",
            requires_python=SpecifierSet(">=3.11"),
            source_url="git+https://github.com/x/y.git@30df5446",
        )


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink layout")
def test_environment_mates_pass_venv_probe(shared_env, tmp_path):
    import sys as _sys

    venv = tmp_path / ".venv-mace"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(
        f"home = {_sys.base_prefix}\nversion = 3.11.0\n", encoding="utf-8"
    )
    (venv / "bin" / "python").symlink_to(Path(_sys.executable))
    # Find the actual interpreter version directory used by the symlink.
    actual = f"{_sys.version_info.major}.{_sys.version_info.minor}"
    site = venv / "lib" / f"python{actual}" / "site-packages"
    site.mkdir(parents=True)
    (site / "mace_torch-0.3.16.dist-info").mkdir()
    (site / "hyff-1.5.0.dist-info").mkdir()
    state = venv_contract.inspect_target_venv(
        venv, backend=shared_env["mace"], python_version=actual
    )
    assert state.reusable
    # A third-party backend package is still foreign.
    (site / "deepmd_kit-3.2.1.dist-info").mkdir()
    state = venv_contract.inspect_target_venv(
        venv, backend=shared_env["mace"], python_version=actual
    )
    assert state.refused
    assert "deepmd_kit" in state.foreign

"""§5.12 current GPUMD / NEP format and lookup tests."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import ClassVar

import pytest

from mliport.gpumd.input import build_run_in
from mliport.gpumd.process import resolve_gpumd_executable
from mliport.nep_model_format import (
    gpumd_illegal_model_message,
    read_nep_model_metadata,
)

REPO = Path(__file__).resolve().parents[3]


def _legacy_nep(path: Path) -> Path:
    path.write_text("nep4 2 Li S\n0.1 0.2 0.3\n", encoding="utf-8")
    return path


def _v1_nep(path: Path) -> Path:
    path.write_text(
        "nep 2 Li S\n"
        "format_version 1\n"
        "model nep\n"
        "cutoff 6 6 6 6 60 60\n"
        "n_max 6 6\n"
        "basis_size 8 8\n"
        "l_max 4 4\n"
        "ann 1 1 1\n"
        "energy_reference 0 0\n",
        encoding="utf-8",
    )
    return path


def test_opt_run_in_writes_velocity_before_minimize(tmp_path):
    nep = _legacy_nep(tmp_path / "nep.txt")
    for calc_type, extra in (
        ("sp", {}),
        ("opt", {"fmax": 0.05, "max_steps": 100, "optimizer": "fire"}),
        ("md", {"ensemble": "NVE", "temperature": 300, "timestep_fs": 1, "steps": 10}),
    ):
        text = build_run_in(calc_type=calc_type, nep_path=nep, **extra)
        lines = text.splitlines()
        if calc_type == "opt":
            assert lines.index("velocity 1") < lines.index("minimize fire 0.05 100")
        elif calc_type == "sp":
            assert lines.index("velocity 1") < lines.index("run 1")
        else:
            assert lines.index("velocity 300") < lines.index("run 10")


def test_illegal_model_message_names_detected_format_and_converter(tmp_path):
    legacy = _legacy_nep(tmp_path / "legacy.txt")
    versioned = _v1_nep(tmp_path / "modern.txt")
    assert read_nep_model_metadata(legacy)["format_version"] is None
    assert read_nep_model_metadata(versioned)["format_version"] == 1

    legacy_message = gpumd_illegal_model_message(legacy, "illegal potential model")
    assert legacy_message is not None
    assert "legacy nep4" in legacy_message
    assert "nep_model_converter.py" in legacy_message
    assert "--reverse" not in legacy_message
    assert str(legacy) in legacy_message

    versioned_message = gpumd_illegal_model_message(
        versioned, "Error: illegal potential model"
    )
    assert versioned_message is not None
    assert "format_version 1" in versioned_message
    assert "--reverse" in versioned_message
    assert "nep_model_converter.py" in versioned_message
    assert str(versioned) in versioned_message
    assert gpumd_illegal_model_message(legacy, "some other error") is None


def _executable(path: Path, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_single_gpumd_lookup_order(tmp_path):
    repo = tmp_path / "repo"
    repo_bin = _executable(repo / ".gpumd" / "gpumd")
    path_dir = tmp_path / "pathbin"
    path_bin = _executable(path_dir / "gpumd")
    env_bin = _executable(tmp_path / "env" / "gpumd")
    configured = _executable(tmp_path / "cli" / "gpumd")
    (repo / "models").mkdir(parents=True)
    base_env = {"PATH": str(path_dir)}

    assert resolve_gpumd_executable(str(configured), env=base_env, repo_root=repo) == (
        configured.resolve(),
        "NEP_GPUMD_COMMAND",
    )
    assert resolve_gpumd_executable(
        None,
        env={**base_env, "MLIPORT_GPUMD_COMMAND": str(env_bin)},
        repo_root=repo,
    ) == (env_bin.resolve(), "MLIPORT_GPUMD_COMMAND")
    assert resolve_gpumd_executable(None, env=base_env, repo_root=repo) == (
        repo_bin.resolve(),
        ".gpumd/gpumd",
    )
    repo_bin.unlink()
    assert resolve_gpumd_executable(None, env=base_env, repo_root=repo) == (
        path_bin.resolve(),
        "PATH",
    )
    with pytest.raises(ValueError, match="NEP_GPUMD_COMMAND"):
        resolve_gpumd_executable(
            None, env={"PATH": str(tmp_path / "empty")}, repo_root=repo
        )


def test_gpunep_error_text_is_mapped_to_format_message(tmp_path, monkeypatch):
    from mliport.calculators.nep_calc import NEPCalculatorWrapper

    model = _v1_nep(tmp_path / "modern.txt")
    gpumd = _executable(tmp_path / "gpumd")
    wrapper = NEPCalculatorWrapper(
        model,
        device="cuda:0",
        nep_runtime="ase",
        gpumd_command=gpumd,
    )

    class FakeGPUNEP:
        implemented_properties: ClassVar[list[str]] = ["energy", "forces"]

        def __init__(self, **_kwargs):
            self.results = {}

        def calculate(self, *_args, **_kwargs):
            raise RuntimeError(
                "CalculationFailed: exit code 1\nGPUMD reported:\nError: illegal potential model"
            )

    import types

    module = types.ModuleType("calorine.calculators")
    module.GPUNEP = FakeGPUNEP
    module.CPUNEP = FakeGPUNEP
    package = types.ModuleType("calorine")
    monkeypatch.setitem(sys.modules, "calorine", package)
    monkeypatch.setitem(sys.modules, "calorine.calculators", module)

    calc = wrapper.get_calculator()
    with pytest.raises(RuntimeError, match="nep_model_converter.py") as excinfo:
        calc.calculate()
    assert "--reverse" in str(excinfo.value)
    assert "format_version 1" in str(excinfo.value)


def test_native_runner_failure_message_maps_format(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mliport.gpumd.runner import NativeGPUMDRunner, ProcessOutcome

    model = _v1_nep(tmp_path / "modern.txt")
    gpumd = _executable(tmp_path / "gpumd")
    engine = SimpleNamespace(
        gpumd_command=str(gpumd),
        nep_path=str(model),
        task="bulk",
        device="cuda:0",
    )
    runner = NativeGPUMDRunner(
        engine,
        calc_type="sp",
        output_dir=tmp_path / "out",
        nep_path=str(model),
    )
    stdout = tmp_path / "stdout.log"
    stderr = tmp_path / "stderr.log"
    stdout.write_text("illegal potential model\n", encoding="utf-8")
    stderr.write_text("", encoding="utf-8")
    outcome = ProcessOutcome(
        returncode=1,
        status="exited",
        started_at="now",
        wall_time_s=0.1,
        stdout_path=str(stdout),
        stderr_path=str(stderr),
        cwd=str(tmp_path),
        command=[str(gpumd)],
    )
    message = runner._process_failure_message(outcome)
    assert "nep_model_converter.py" in message
    assert "--reverse" in message


def _run_build_script(tmp_path, *, nvcc_major: str = "12", with_nvcc: bool = True):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    script = repo / "scripts" / "build_gpumd.sh"
    script.write_text(
        (REPO / "scripts" / "build_gpumd.sh").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    source = tmp_path / "GPUMD"
    (source / "src").mkdir(parents=True)
    (source / "src" / "Makefile").write_text(
        "clean:\n\trm -f gpumd\n"
        "gpumd:\n\tprintf '#!/bin/sh\\nexit 0\\n' > gpumd\n\tchmod +x gpumd\n",
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _executable(
        bin_dir / "nvidia-smi",
        "#!/bin/sh\necho 7.0\n",
    )
    if with_nvcc:
        _executable(
            bin_dir / "nvcc",
            f"#!/bin/sh\necho 'Cuda compilation tools, release {nvcc_major}.9, V{nvcc_major}.9.86'\n",
        )
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:/usr/bin:/bin"
    result = subprocess.run(
        ["bash", str(script), "--source", str(source)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return repo, result


def test_build_gpumd_script_installs_binary_and_record(tmp_path):
    repo, result = _run_build_script(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    installed = repo / ".gpumd" / "gpumd"
    assert installed.is_file() and os.access(installed, os.X_OK)
    record = json.loads((repo / ".gpumd" / "gpumd.json").read_text())
    assert record["architecture"] == "sm_70"
    assert record["toolkit"] == "12.9"
    assert record["commit"] == "unknown"  # --source checkout has no git repo
    assert len(record["sha256"]) == 64


def test_build_gpumd_script_refuses_cuda13_on_volta_and_missing_nvcc(tmp_path):
    _repo, result = _run_build_script(tmp_path / "cuda13", nvcc_major="13")
    assert result.returncode != 0
    assert "CUDA 13" in result.stderr and "CUDA 12" in result.stderr
    _repo2, result2 = _run_build_script(tmp_path / "nonvcc", with_nvcc=False)
    assert result2.returncode != 0
    assert "nvcc" in result2.stderr


def test_compatibility_pins_calorine_git_commit():
    from mliport.install.compatibility import BACKENDS

    backend = BACKENDS["nep"]
    assert backend.version == "4.1"
    assert "gitlab.com/materials-modeling/calorine.git" in backend.requirement
    assert "aac49837b1fc82a9c26f6b39bcc048bafb23efe5" in backend.requirement

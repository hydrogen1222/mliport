"""``NEP_RUNTIME=wpe``: native GPUMD with the Wisevolve Potential Engine."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from ase import Atoms

from mliport.engine import CalculationEngine, EngineConfig
from mliport.gpumd import wpe
from mliport.gpumd.process import resolve_gpumd_executable
from mliport.gpumd.runner import NativeGPUMDRunner

REPO = Path(__file__).resolve().parents[3]
BANNER = (
    "Potential engine: Wisevolve Potential Engine 1.0.0\n"
    "Citation: Hekai Bu and Zheyong Fan, arXiv:2610.17366 (2026)\n"
)
SP_FRAME = (
    "2\n"
    'Time=0.0 pbc="T T T" Lattice="10 0 0 0 10 0 0 0 10" energy=-1.5 '
    'virial="1 0 0 0 1 0 0 0 1" Properties=species:S:1:pos:R:3:forces:R:3\n'
    "Li 0 0 0 0 0 0.1\nS 2 0 0 0 0 -0.1\n"
)


def _nep(path: Path, *, token="nep4_zbl", l_max="4 2 1", ann="80 1") -> Path:
    path.write_text(
        f"{token} 2 Li S\nzbl 0.7 1.4\ncutoff 6 5 100 50\nn_max 6 6\n"
        f"basis_size 5 5\nl_max {l_max}\nANN {ann}\n0.1\n",
        encoding="utf-8",
    )
    return path


def _elf(path: Path, *, with_wpe: bool) -> Path:
    """Not a program: only what the linkage check reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    name = b"libwisevolve_potential.so.1" if with_wpe else b"libcublas.so.12"
    path.write_bytes(b"\x7fELF" + b"\0" * 60 + name + b"\0")
    path.chmod(0o755)
    return path


def _stub(path: Path, *, banner: str) -> Path:
    path.write_text(
        "#!/bin/sh\n[ -f run.in ] || exit 0\n"
        f"cat <<'OUT'\n{banner}OUT\ncat > sp.xyz <<'XYZ'\n{SP_FRAME}XYZ\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _run(tmp_path: Path, *, runtime: str, banner: str):
    runner = NativeGPUMDRunner(
        None,
        calc_type="sp",
        output_dir=tmp_path / "run",
        gpumd_command=str(_stub(tmp_path / "stub.sh", banner=banner)),
        nep_path=_nep(tmp_path / "nep.txt"),
        nep_runtime=runtime,
        verbose=False,
    )
    atoms = Atoms("LiS", positions=[[0, 0, 0], [2, 0, 0]], cell=[10] * 3, pbc=True)
    return runner.execute(atoms)


def _manifest(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "run" / "manifest.json").read_text("utf-8"))


def test_engine_version_is_recorded(tmp_path):
    result = _run(tmp_path, runtime="wpe", banner=BANNER)

    assert result["status"] == "completed"
    assert result["energy"] == pytest.approx(-1.5)
    provenance = _manifest(tmp_path)["provenance"]
    assert provenance["identity"]["nep_runtime"] == "wpe"
    assert provenance["potential_engine"] == {
        "name": "Wisevolve Potential Engine",
        "version": "1.0.0",
    }


@pytest.mark.parametrize(
    ("runtime", "banner", "used"),
    [("wpe", "", "GPUMD's own NEP code"), ("gpumd", BANNER, "WPE computed")],
)
def test_wrapper_that_starts_the_other_engine_fails(tmp_path, runtime, banner, used):
    with pytest.raises(RuntimeError, match=used):
        _run(tmp_path, runtime=runtime, banner=banner)
    assert _manifest(tmp_path)["status"] == "failed"


def test_lookup_never_falls_back_to_the_other_program(tmp_path):
    plain = _elf(tmp_path / ".gpumd" / "gpumd", with_wpe=False)
    env = {"PATH": str(tmp_path / "empty")}
    with pytest.raises(ValueError, match="gpumd-wpe"):
        resolve_gpumd_executable(None, env=env, repo_root=tmp_path, runtime="wpe")

    with_engine = _elf(tmp_path / ".gpumd" / "gpumd-wpe", with_wpe=True)
    assert resolve_gpumd_executable(
        None, env=env, repo_root=tmp_path, runtime="wpe"
    ) == (with_engine.resolve(), ".gpumd/gpumd-wpe")
    assert resolve_gpumd_executable(None, env=env, repo_root=tmp_path) == (
        plain.resolve(),
        ".gpumd/gpumd",
    )


def test_binary_and_runtime_must_match(tmp_path):
    plain = _elf(tmp_path / "gpumd", with_wpe=False)
    with_engine = _elf(tmp_path / "gpumd-wpe", with_wpe=True)
    with pytest.raises(ValueError, match="not linked with libwisevolve_potential"):
        resolve_gpumd_executable(plain, runtime="wpe")
    with pytest.raises(ValueError, match="Set NEP_RUNTIME=wpe"):
        resolve_gpumd_executable(with_engine, runtime="gpumd")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"l_max": "6 2 1"}, "l_max of 4"),
        ({"ann": "300 1"}, "256 hidden neurons"),
        ({"token": "nep3"}, "NEP4"),
    ],
)
def test_model_shapes_wpe_cannot_evaluate_are_refused(tmp_path, change, reason):
    with pytest.raises(ValueError, match=reason):
        wpe.require_supported_model(_nep(tmp_path / "nep.txt", **change))


def test_versioned_model_is_refused_with_the_converter_command(tmp_path):
    model = tmp_path / "nep89.txt"
    model.write_text(
        "nep 2 Li S\nformat_version 1\nmodel nep\ncutoff 6 5 100 50\nn_max 6 6\n"
        "basis_size 5 5\nl_max 4 2 1\nann 80 1\nenergy_reference 0 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="--reverse .*nep89.txt .*nep89-nep4.txt"):
        wpe.require_supported_model(model)


def _engine(tmp_path, *, command: Path, **overrides) -> CalculationEngine:
    config = {
        "calc_type": "md",
        "model_path": str(_nep(tmp_path / "nep.txt")),
        "model_type": "nep",
        "task": "bulk",
        "device": "cuda",
        "output_dir": str(tmp_path / "out"),
        "calculator_options": {
            "nep_runtime": "wpe",
            "nep_gpumd_command": str(command),
        },
    }
    config.update(overrides)
    return CalculationEngine(EngineConfig(**config))


def test_engine_accepts_wpe_and_refuses_cpu_and_neb(tmp_path):
    command = _elf(tmp_path / "gpumd-wpe", with_wpe=True)
    assert _engine(tmp_path, command=command).uses_native_gpumd
    with pytest.raises(ValueError, match="NEP_RUNTIME=wpe has no CPU"):
        _engine(tmp_path, command=command, device="cpu")
    with pytest.raises(ValueError, match="NEP_RUNTIME=wpe does not support"):
        _engine(tmp_path, command=command, calc_type="neb")


def test_engine_checks_the_model_before_it_creates_output(tmp_path):
    command = _elf(tmp_path / "gpumd-wpe", with_wpe=True)
    model = _nep(tmp_path / "large.txt", ann="300 1")
    with pytest.raises(ValueError, match="hidden neurons"):
        _engine(tmp_path, command=command, model_path=str(model))
    assert not (tmp_path / "out").exists()


# --- scripts/build_gpumd.sh --wpe -------------------------------------------


def _executable(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)


def _build(tmp_path: Path, *, same_header: bool = True, has_n1: bool = True):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(REPO / "scripts" / "build_gpumd.sh", repo / "scripts")
    source = tmp_path / "GPUMD" / "src"
    (source / "lib" / "wpe").mkdir(parents=True)
    (source / "force").mkdir()
    header = "lib/wpe/wisevolve_potential_api.h"
    (source / header).write_text("api 1\n" if same_header else "api  1\n")
    (source / "force" / "potential.cuh").write_text("int N1;\n" if has_n1 else "\n")
    (source / "makefile_wpe").write_text(
        "clean:\n\trm -f gpumd-wpe\n"
        "gpumd-wpe:\n\techo $(WPE_ROOT) $(WPE_SO_ROOT) > arguments\n"
        "\tprintf '#!/bin/sh\\n' > gpumd-wpe\n\tchmod +x gpumd-wpe\n"
    )
    public = tmp_path / "WPE"
    (public / "include").mkdir(parents=True)
    (public / "include" / "wisevolve_potential_api.h").write_text("api 1\n")
    (public / "integration" / "gpumd").mkdir(parents=True)
    (public / "integration" / "gpumd" / "wpe_adapter.cu").write_text("")
    (public / "integration" / "gpumd" / "wpe_adapter.cuh").write_text("N1 = 0;\n")
    library = tmp_path / "wpe.so"
    (library / "lib").mkdir(parents=True)
    (library / "lib" / "libwisevolve_potential.so").write_text("")
    tools = tmp_path / "bin"
    _executable(tools / "nvidia-smi", "echo 7.0\n")
    _executable(tools / "nvcc", "echo 'Cuda compilation tools, release 12.6, V12.6'\n")
    result = subprocess.run(
        [
            *("bash", str(repo / "scripts" / "build_gpumd.sh")),
            *("--wpe", str(public), "--wpe-lib", str(library)),
            *("--source", str(source.parent)),
        ],
        env={**os.environ, "PATH": f"{tools}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    return repo / ".gpumd", source, result


def test_build_script_installs_gpumd_wpe_beside_gpumd(tmp_path):
    installed, source, result = _build(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(p.name for p in installed.iterdir()) == [
        "gpumd-wpe",
        "gpumd-wpe.json",
    ]
    assert json.loads((installed / "gpumd-wpe.json").read_text())["toolkit"] == "12.6"
    arguments = (source / "arguments").read_text().split()
    assert arguments == [str(tmp_path / "WPE"), str(tmp_path / "wpe.so")]


@pytest.mark.parametrize("difference", [{"same_header": False}, {"has_n1": False}])
def test_build_script_refuses_a_gpumd_the_adapter_does_not_fit(tmp_path, difference):
    installed, _source, result = _build(tmp_path, **difference)
    assert result.returncode != 0
    assert "does not match the WPE release" in result.stderr
    assert wpe.WPE_GPUMD_COMMIT in result.stderr
    assert not installed.exists()


def test_build_script_and_module_name_the_same_commit():
    script = (REPO / "scripts" / "build_gpumd.sh").read_text(encoding="utf-8")
    assert re.search(r'WPE_TESTED_COMMIT="(\w+)"', script)[1] == wpe.WPE_GPUMD_COMMIT

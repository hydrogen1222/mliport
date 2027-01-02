"""Integration tests for the thin shell installer bootstrap."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("flag", ["--help", "-h", "--dry-run"])
def test_read_only_bootstrap_missing_runtime_never_downloads(tmp_path, flag):
    calls = tmp_path / "calls"
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        "#!/bin/bash\n" f"printf '%s\\n' \"$*\" >> {str(calls)!r}\n" "exit 1\n"
    )
    fake_uv.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
    env.pop("MLIPORT_INSTALL_PYTHON", None)
    result = subprocess.run(
        ["bash", "scripts/install_mliport.sh", flag],
        cwd=Path(__file__).resolve().parents[3],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == (1 if flag == "--dry-run" else 0)
    assert calls.read_text().splitlines() == ["python find 3.12"]
    if flag != "--dry-run":
        assert "Usage:" in result.stdout


def test_bootstrap_preserves_argv_and_runtime_path_with_spaces(tmp_path):
    calls = tmp_path / "argv.json"
    runtime = tmp_path / "runtime with spaces"
    runtime.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        f"open({str(calls)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    runtime.chmod(0o755)
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(f"#!/bin/bash\nprintf '%s\\n' {str(runtime)!r}\n")
    fake_uv.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
    args = ["--dry-run", "--engines", "mace, dpa", "--source", "custom"]
    result = subprocess.run(
        ["bash", "scripts/install_mliport.sh", *args],
        cwd=Path(__file__).resolve().parents[3],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(calls.read_text()) == ["-m", "mliport.install", *args]


@pytest.mark.parametrize(
    ("source_args", "expected_python"),
    [
        (["--source", "offline"], "3.12"),
        (["--source=offline"], "3.12"),
        (["--source", "china", "--source", "offline"], "3.12"),
        (["--source", "offline", "--python", "3.10"], "3.10"),
        (["--python=3.11", "--source=offline"], "3.11"),
    ],
)
def test_offline_bootstrap_never_downloads_python(
    tmp_path: Path, source_args: list[str], expected_python: str
) -> None:
    calls = tmp_path / "uv-calls.txt"
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s\\n' \"$*\" >> {str(calls)!r}\n"
        'if [[ "$1 $2" == "python find" ]]; then exit 1; fi\n'
        'if [[ "$1 $2" == "python install" ]]; then exit 88; fi\n'
        "exit 99\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    env = os.environ.copy()
    env.pop("MLIPORT_INSTALL_PYTHON", None)
    env["PATH"] = f"{tmp_path}:{env['PATH']}"

    result = subprocess.run(
        ["bash", "scripts/install_mliport.sh", *source_args, "--dry-run"],
        cwd=Path(__file__).resolve().parents[3],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "offline mode requires an existing Python" in result.stderr
    assert calls.read_text(encoding="utf-8").splitlines() == [
        f"python find {expected_python}"
    ]


def test_final_non_offline_source_dry_run_never_bootstraps(
    tmp_path: Path,
) -> None:
    calls = tmp_path / "uv-calls.txt"
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n" f"printf '%s\\n' \"$*\" >> {str(calls)!r}\n" "exit 1\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    env = os.environ.copy()
    env.pop("MLIPORT_INSTALL_PYTHON", None)
    env["PATH"] = f"{tmp_path}:{env['PATH']}"

    result = subprocess.run(
        [
            "bash",
            "scripts/install_mliport.sh",
            "--source",
            "offline",
            "--source=official",
            "--dry-run",
        ],
        cwd=Path(__file__).resolve().parents[3],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert calls.read_text(encoding="utf-8").splitlines() == [
        "python find 3.12",
    ]


def test_invalid_target_python_fails_before_uv_download(tmp_path: Path) -> None:
    calls = tmp_path / "uv-calls.txt"
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s\\n' \"$*\" >> {str(calls)!r}\n"
        "exit 99\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    env = os.environ.copy()
    env.pop("MLIPORT_INSTALL_PYTHON", None)
    env["PATH"] = f"{tmp_path}:{env['PATH']}"

    result = subprocess.run(
        ["bash", "scripts/install_mliport.sh", "--python", "3.9", "--dry-run"],
        cwd=Path(__file__).resolve().parents[3],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "unsupported Python 3.9" in result.stderr
    assert not calls.exists()


# --- RC-06: online install decouples the planner runtime from the target runtime ---


def test_online_explicit_planner_override_skips_target_lookup(tmp_path: Path) -> None:
    """MLIPORT_INSTALL_PYTHON plans the install; the target env is built later by uv."""
    calls = tmp_path / "uv-calls.txt"
    marker = tmp_path / "venv-step-marker"
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s\\n' \"$*\" >> {str(calls)!r}\n"
        'if [[ "$1 $2" == "python find" ]]; then exit 1; fi\n'
        f'if [[ "$1" == "venv" ]]; then touch {str(marker)!r}; exit 42; fi\n'
        "exit 42\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    env = os.environ.copy()
    env["MLIPORT_INSTALL_PYTHON"] = sys.executable
    env["PATH"] = f"{tmp_path}:{env['PATH']}"

    result = subprocess.run(
        [
            "bash",
            "scripts/install_mliport.sh",
            "--engines",
            "mace",
            "--source",
            "official",
            "--non-interactive",
        ],
        cwd=Path(__file__).resolve().parents[3],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    # The planner override must be honoured: no `uv python find` preflight at all.
    assert calls.read_text(encoding="utf-8").splitlines() == [
        "venv --python 3.12 --allow-existing .venv-mace"
    ]
    # The full plan validated (engine x target-python matrix accepted) and the
    # run reached the venv step, where the stub uv aborts with exit 42.
    assert marker.exists(), result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "Create .venv-mace" in output or "Reuse existing .venv-mace" in output
    assert "Planner runtime:" not in result.stdout + result.stderr


def test_online_planner_falls_back_to_local_runtime_when_target_absent(
    tmp_path: Path,
) -> None:
    """Missing target interpreter must not abort the online install before planning."""
    calls = tmp_path / "uv-calls.txt"
    marker = tmp_path / "venv-step-marker"
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s\\n' \"$*\" >> {str(calls)!r}\n"
        'if [[ "$1 $2" == "python find" ]]; then exit 1; fi\n'
        f'if [[ "$1" == "venv" ]]; then touch {str(marker)!r}; exit 42; fi\n'
        "exit 42\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    # A local python3.12 that satisfies the planner contract (any interpreter
    # 3.10-3.13 with packaging installed). Delegating via a shim instead of a
    # symlink matters: a symlink to a uv-venv python resolves past the venv
    # (bin/python is itself a symlink to the managed interpreter), so the
    # planner check would run against the bare managed interpreter and lose
    # the venv's site-packages.
    stub = tmp_path / "python3.12"
    stub.write_text(
        "#!/usr/bin/env bash\n" f'exec {shlex.quote(sys.executable)} "$@"\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)
    env = os.environ.copy()
    env.pop("MLIPORT_INSTALL_PYTHON", None)
    env["PATH"] = f"{tmp_path}:{env['PATH']}"

    result = subprocess.run(
        [
            "bash",
            "scripts/install_mliport.sh",
            "--engines",
            "mace",
            "--source",
            "official",
            "--non-interactive",
        ],
        cwd=Path(__file__).resolve().parents[3],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert not any(
        "preflight requires an existing Python" in line for line in output.splitlines()
    )
    assert "Planner runtime: " in output
    assert "(target environment: Python 3.12)" in output
    # The only pre-plan uv call is the never-downloading `python find` lookup.
    assert calls.read_text(encoding="utf-8").splitlines()[0] == "python find 3.12"
    assert marker.exists(), output


def test_online_invalid_target_python_fails_closed_before_any_uv_call(
    tmp_path: Path,
) -> None:
    """An engine-incompatible target must fail at plan validation, before downloads."""
    calls = tmp_path / "uv-calls.txt"
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s\\n' \"$*\" >> {str(calls)!r}\n"
        "exit 99\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    env = os.environ.copy()
    env["MLIPORT_INSTALL_PYTHON"] = sys.executable
    env["PATH"] = f"{tmp_path}:{env['PATH']}"

    result = subprocess.run(
        [
            "bash",
            "scripts/install_mliport.sh",
            "--engines",
            "uma",
            "--python",
            "3.10",
            "--non-interactive",
        ],
        cwd=Path(__file__).resolve().parents[3],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "No environment changes were made" in output
    assert not calls.exists(), calls.read_text(encoding="utf-8")

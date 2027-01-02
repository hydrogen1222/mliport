"""Tests for the interactive Python-native installer CLI."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from mliport.install import cli
from mliport.install.plan import InstallPlanError
from mliport.install.venv_contract import VenvState, Verdict


def _fake_probe_results():
    from mliport.install.sources import ProbeResult

    def row(channel, name, label, url, *, kind="index", rank=1, index_url=None):
        return ProbeResult(
            channel=channel,
            name=name,
            label=label,
            url_template=url,
            kind=kind,
            listing_url=url,
            index_url=index_url or url,
            file_host=f"{name}.example",
            speed_bps=10e6 / rank,
            listing_seconds=0.1,
            estimated_seconds=1.0 * rank,
            note="",
            usable=True,
            rank=rank,
        )

    pypi = [
        row(
            "pypi",
            "tuna",
            "China: TUNA",
            "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple",
        ),
        row(
            "pypi",
            "ustc",
            "China: USTC",
            "https://mirrors.ustc.edu.cn/pypi/simple/",
            rank=2,
        ),
    ]
    torch = [
        row(
            "pytorch",
            "aliyun",
            "Aliyun PyTorch",
            "https://mirrors.aliyun.com/pytorch-wheels/{cuda_tag}/",
            kind="flat",
        )
    ]
    return {"pypi": pypi, "pytorch": torch}


def _absent_venv(venv, **_kwargs) -> VenvState:
    """Stub the existing-environment contract: nothing exists yet."""
    return VenvState(path=Path(venv), verdict=Verdict.ABSENT)


def test_executor_uses_managed_source_environment(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UV_INDEX_URL", "https://wrong.example/simple")
    monkeypatch.setenv("UV_FIND_LINKS", "https://wrong.example/wheels")
    monkeypatch.setattr(cli, "detect_gpus", lambda: None)
    monkeypatch.setattr(cli, "inspect_target_venv", _absent_venv)
    calls = []

    def execute(argv, **kwargs):
        calls.append((argv, kwargs["env"]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", execute)
    assert (
        cli.main(
            [
                "--engines",
                "mace",
                "--device",
                "cpu",
                "--source",
                "official",
                "--skip-doctor",
                "--non-interactive",
            ]
        )
        == 0
    )
    assert calls
    for _argv, env in calls:
        assert "UV_INDEX_URL" not in env
        assert "UV_FIND_LINKS" not in env
        assert env["UV_NO_CONFIG"] == "1"


def test_china_source_prompt_accepts_number_after_invalid_input(capsys) -> None:
    answers = iter(["not-a-number", "6", "3"])

    selected = cli._prompt_china_source(lambda _prompt: next(answers))

    assert selected == "china-ustc"
    captured = capsys.readouterr()
    assert "1) China: TUNA" in captured.err
    assert "5) Official" in captured.err
    assert captured.err.count("Invalid choice") == 2


def test_china_source_prompt_empty_response_keeps_historical_default() -> None:
    assert cli._prompt_china_source(lambda _prompt: "") == "china"


def test_china_source_prompt_eof_fails_closed() -> None:
    def _eof(_prompt: str) -> str:
        raise EOFError

    with pytest.raises(InstallPlanError, match="cancelled"):
        cli._prompt_china_source(_eof)


def test_china_source_interactive_selection_reaches_plan(monkeypatch, capsys) -> None:
    results = _fake_probe_results()
    monkeypatch.setattr(cli, "detect_gpus", lambda: None)
    monkeypatch.setattr(cli, "_can_prompt_for_source", lambda: True)
    monkeypatch.setattr(cli.source_mod, "probe_sources", lambda *a, **k: results)
    monkeypatch.setattr(
        cli,
        "_prompt_measured_sources",
        lambda results: (results["pypi"][1], results["pytorch"][0]),
    )
    monkeypatch.setattr(cli, "inspect_target_venv", _absent_venv)

    result = cli.main(
        [
            "--engines",
            "dpa",
            "--device",
            "cpu",
            "--source",
            "china",
            "--skip-doctor",
            "--dry-run",
        ]
    )

    assert result == 0
    output = capsys.readouterr().out
    assert "Source   : china" in output
    assert "torch==2.11.0+cpu" in output
    assert "mirrors.aliyun.com/pytorch-wheels/cpu" in output
    assert "mirrors.ustc.edu.cn/pypi/simple" in output


def test_china_source_non_interactive_never_prompts(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "detect_gpus", lambda: None)
    monkeypatch.setattr(cli, "_can_prompt_for_source", lambda: True)
    monkeypatch.setattr(
        cli,
        "_prompt_measured_sources",
        lambda: pytest.fail("non-interactive mode must not prompt"),
    )
    monkeypatch.setattr(
        cli.source_mod, "probe_sources", lambda *a, **k: _fake_probe_results()
    )
    monkeypatch.setattr(cli, "inspect_target_venv", _absent_venv)

    result = cli.main(
        [
            "--engines",
            "uma",
            "--device",
            "cpu",
            "--source",
            "china",
            "--non-interactive",
            "--skip-doctor",
            "--dry-run",
        ]
    )

    assert result == 0
    output = capsys.readouterr().out
    assert "Source   : china" in output
    assert "tuna.tsinghua.edu.cn" in output
    assert "Selected source:" in output


def test_china_source_non_terminal_input_never_prompts(monkeypatch) -> None:
    monkeypatch.setattr(cli, "detect_gpus", lambda: None)
    monkeypatch.setattr(cli, "_can_prompt_for_source", lambda: False)
    monkeypatch.setattr(
        cli,
        "_prompt_measured_sources",
        lambda: pytest.fail("non-terminal input must not prompt"),
    )
    monkeypatch.setattr(
        cli.source_mod, "probe_sources", lambda *a, **k: _fake_probe_results()
    )
    monkeypatch.setattr(cli, "inspect_target_venv", _absent_venv)

    assert (
        cli.main(
            [
                "--engines",
                "uma",
                "--device",
                "cpu",
                "--source",
                "china",
                "--skip-doctor",
                "--dry-run",
            ]
        )
        == 0
    )


def test_cancelled_interactive_source_returns_cli_error(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "detect_gpus", lambda: None)
    monkeypatch.setattr(cli, "_can_prompt_for_source", lambda: True)
    monkeypatch.setattr(
        cli.source_mod, "probe_sources", lambda *a, **k: _fake_probe_results()
    )
    monkeypatch.setattr(
        cli,
        "_prompt_measured_sources",
        lambda results: (_ for _ in ()).throw(
            InstallPlanError("Source selection cancelled.")
        ),
    )

    assert cli.main(["--source", "china", "--dry-run"]) == 2
    assert "Source selection cancelled" in capsys.readouterr().err


def test_engines_accept_space_and_comma_separated_forms():
    """README uses `--engines mace dpa grace uma`; the CLI must accept it.

    Regression INSTALL-002: the documented space-separated form was rejected
    because argparse only accepted one comma-separated argument.
    """
    from mliport.install.cli import _parser, normalize_engine_args

    space = _parser().parse_args(["--engines", "mace", "dpa", "grace", "uma"])
    assert normalize_engine_args(space.engines) == ["mace", "dpa", "grace", "uma"]

    comma = _parser().parse_args(["--engines", "mace,dpa,grace,uma"])
    assert normalize_engine_args(comma.engines) == ["mace", "dpa", "grace", "uma"]

    mixed = _parser().parse_args(["--engines", "mace,dpa", "grace", "uma"])
    assert normalize_engine_args(mixed.engines) == ["mace", "dpa", "grace", "uma"]

    default = _parser().parse_args([])
    assert normalize_engine_args(default.engines) == ["uma", "mace", "dpa", "grace"]


def test_alias_duplicates_and_case_share_one_canonical_install_and_launcher(
    monkeypatch, tmp_path, capsys
) -> None:
    """A successful plan must not fail during launcher creation.

    In particular, fairchem maps to uma, duplicate engines produce only one
    target, and input casing is not a separate launcher identity.
    """
    from types import SimpleNamespace

    from mliport.install import launcher

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "detect_gpus", lambda: None)
    monkeypatch.setattr(cli, "inspect_target_venv", _absent_venv)
    commands = []
    launched = []

    def execute(argv, **_kwargs):
        commands.append(argv)
        return SimpleNamespace(returncode=0)

    def fake_launchers(engines, cwd):
        launched.append((list(engines), Path(cwd)))
        return [Path(cwd) / "bin" / f"mliport-{engine}" for engine in engines]

    monkeypatch.setattr(cli.subprocess, "run", execute)
    monkeypatch.setattr(launcher, "create_launchers", fake_launchers)
    requested = [
        "--engines",
        "fairchem,mace",
        "UMA",
        "MACE",
        "--device",
        "cpu",
        "--skip-doctor",
        "--non-interactive",
    ]
    assert cli.main(requested) == 0
    assert launched == [(["uma", "mace"], tmp_path)]
    venv_steps = [argv for argv in commands if argv[:2] == ["uv", "venv"]]
    assert len(venv_steps) == 2
    assert {argv[-1] for argv in venv_steps} == {".venv", ".venv-mace"}

    assert cli.main([*requested, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert f"would create {launcher.launcher_path('uma', tmp_path)}" in out
    assert f"would create {launcher.launcher_path('mace', tmp_path)}" in out
    assert "mliport-fairchem" not in out


def test_plan_installs_all_user_features_for_every_engine():
    """INSTALL-003: one-command install must include analysis/transport/
    electrolyte/plotting features, not just the backend runtime."""
    from mliport.install.plan import generate_plan

    plan = generate_plan(
        gpus=None,
        engines=["mace", "dpa", "grace", "uma"],
        source="auto",
        python_version="3.12",
        device="cpu",
        clean=False,
        verify=False,
    )
    package_steps = [
        step
        for step in plan.steps
        if step.stage == "pip"
        and "-e" in step.argv
        and any("mliport" in arg for arg in step.argv)
    ]
    assert len(package_steps) == 4
    for step in package_steps:
        joined = " ".join(step.argv)
        assert "./mliport[analysis-all]" in joined, joined


def test_dpa_plan_installs_mpich_for_deepmd_torch_ops():
    """INSTALL-005: deepmd.pt.cxx_op reads mpich metadata at model load.

    The upstream deepmd-kit[torch] extra declares mpich; installing the bare
    distribution (as the fresh README install did) leaves DPA unusable with
    `No package metadata was found for mpich`.
    """
    from mliport.install.plan import generate_plan

    plan = generate_plan(
        gpus=None,
        engines=["dpa"],
        source="auto",
        python_version="3.12",
        device="cpu",
        clean=False,
        verify=False,
    )
    joined = " ".join(arg for step in plan.steps for arg in step.argv)
    assert "deepmd-kit" in joined
    assert "mpich" in joined, joined


def _stub_executor(monkeypatch) -> list:
    from types import SimpleNamespace

    calls: list = []

    def execute(argv, **kwargs):
        calls.append((argv, kwargs["env"]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cli.subprocess, "run", execute)
    monkeypatch.setattr(cli, "detect_gpus", lambda: None)
    return calls


def test_incompatible_existing_environment_is_refused_before_any_step(
    monkeypatch, capsys
) -> None:
    """The contract runs first: nothing is executed for a refused venv."""
    calls = _stub_executor(monkeypatch)
    monkeypatch.setattr(
        cli,
        "inspect_target_venv",
        lambda venv, **_kwargs: VenvState(
            path=Path(venv),
            verdict=Verdict.INCOMPATIBLE,
            reason="not_a_venv",
            detail=f"{venv} exists but is not a virtual environment (no pyvenv.cfg)",
        ),
    )

    assert (
        cli.main(
            [
                "--engines",
                "nep",
                "--device",
                "cpu",
                "--source",
                "official",
                "--skip-doctor",
                "--non-interactive",
            ]
        )
        == 2
    )
    assert calls == [], "no install step may run for a refused environment"
    err = capsys.readouterr().err
    assert "--clean" in err
    assert "Nothing was changed" in err
    assert ".venv-nep" in err


def test_compatible_existing_environment_is_reused(monkeypatch, capsys) -> None:
    calls = _stub_executor(monkeypatch)
    monkeypatch.setattr(
        cli,
        "inspect_target_venv",
        lambda venv, **_kwargs: VenvState(
            path=Path(venv), verdict=Verdict.REUSE, python_version="3.12"
        ),
    )

    assert (
        cli.main(
            [
                "--engines",
                "nep",
                "--device",
                "cpu",
                "--source",
                "official",
                "--skip-doctor",
                "--non-interactive",
            ]
        )
        == 0
    )
    assert calls, "a reusable environment still gets its pinned packages resolved"
    venv_calls = [argv for argv, _env in calls if argv[:2] == ["uv", "venv"]]
    assert venv_calls and all("--allow-existing" in argv for argv in venv_calls)
    out = capsys.readouterr().out
    assert "Reusing existing" in out
    assert "Create .venv-nep" not in out
    assert "Reuse existing .venv-nep" in out


def test_clean_skips_the_contract_and_rebuilds(monkeypatch, capsys) -> None:
    calls = _stub_executor(monkeypatch)

    def explode(*_args, **_kwargs):  # pragma: no cover - must not be called
        raise AssertionError("--clean must not inspect the existing environment")

    monkeypatch.setattr(cli, "inspect_target_venv", explode)

    assert (
        cli.main(
            [
                "--engines",
                "nep",
                "--device",
                "cpu",
                "--source",
                "official",
                "--skip-doctor",
                "--non-interactive",
                "--clean",
            ]
        )
        == 0
    )
    argv_list = [argv for argv, _env in calls if argv and argv[0] != "git"]
    assert argv_list[0][0] == sys.executable
    assert argv_list[0][1] == "-c"
    assert argv_list[0][-1] == ".venv-nep"
    assert not any(
        "Reusing existing" in line for line in capsys.readouterr().out.splitlines()
    )

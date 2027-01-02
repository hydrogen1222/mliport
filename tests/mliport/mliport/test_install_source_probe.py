"""§5.11 installer source probing tests against local HTTP servers."""

from __future__ import annotations

import io
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from mliport.install.sources import (
    MirrorCandidate,
    ProbeResult,
    probe_sources,
    resolve_source,
    source_environment,
)


class _Mirror:
    """Tiny local HTTP server with scripted routes."""

    def __init__(self) -> None:
        self.routes: dict[str, object] = {}
        mirror = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:  # noqa: D102
                pass

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                route = mirror.routes.get(path)
                if route is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                status, headers, body = route(self)  # type: ignore[operator]
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.netloc = f"127.0.0.1:{self.server.server_address[1]}"

    @property
    def base(self) -> str:
        return f"http://{self.netloc}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def add_index(
        self, project: str, filenames: list[str], *, delay: float = 0.0
    ) -> None:
        links = "".join(f'<a href="/files/{name}">{name}</a>\n' for name in filenames)
        body = f"<html><body>{links}</body></html>".encode()
        self.routes[f"/simple/{project}/"] = lambda _req: (
            200,
            {"Content-Type": "text/html"},
            body,
        )

    def add_redirect_index(self, project: str, target_base: str, filename: str) -> None:
        body = (
            f'<html><body><a href="{target_base}/files/{filename}">{filename}</a>'
            "</body></html>"
        ).encode()
        self.routes[f"/simple/{project}/"] = lambda _req: (
            200,
            {"Content-Type": "text/html"},
            body,
        )

    def add_file(
        self,
        filename: str,
        *,
        size: int = 512 * 1024,
        delay: float = 0.0,
        redirect_to: str | None = None,
    ) -> None:
        data = b"x" * size

        def route(request) -> tuple[int, dict, bytes]:
            if delay:
                time.sleep(delay)
            if redirect_to is not None:
                return 302, {"Location": f"{redirect_to}/files/{filename}"}, b""
            range_header = request.headers.get("Range", "")
            if range_header.startswith("bytes="):
                start_text, _, end_text = range_header[6:].partition("-")
                start = int(start_text or 0)
                end = int(end_text) if end_text else len(data) - 1
                end = min(end, len(data) - 1)
                chunk = data[start : end + 1]
                return (
                    206,
                    {
                        "Content-Range": f"bytes {start}-{end}/{len(data)}",
                        "Content-Type": "application/octet-stream",
                    },
                    chunk,
                )
            return (
                200,
                {"Content-Type": "application/octet-stream"},
                data,
            )

        self.routes[f"/files/{filename}"] = route


@pytest.fixture()
def mirrors():
    created: list[_Mirror] = []

    def make() -> _Mirror:
        mirror = _Mirror()
        created.append(mirror)
        return mirror

    yield make
    for mirror in created:
        mirror.close()


def _candidate(name: str, base: str, *, channel: str = "pypi", kind: str = "index"):
    return MirrorCandidate(
        name=name,
        label=name.upper(),
        channel=channel,
        url=f"{base}/simple" if channel == "pypi" else base,
        kind=kind,
    )


def _wheel(name: str, version: str) -> str:
    dist = name.replace("-", "_")
    return f"{dist}-{version}-py3-none-manylinux_2_28_x86_64.whl"


def test_probe_stale_index_is_dropped(mirrors):
    stale = mirrors()
    stale.add_index("demo-pkg", [_wheel("demo-pkg", "1.0.0")])
    stale.add_file(_wheel("demo-pkg", "1.0.0"))
    results = probe_sources(
        ["demo-pkg==1.2.3"],
        total_budget=5,
        check_timeout=2,
        measure_time_limit=0.3,
        pypi_candidates=[_candidate("stale", stale.base)],
        pytorch_candidates=[],
    )
    row = results["pypi"][0]
    assert not row.usable
    assert "missing pinned demo-pkg==1.2.3" in row.note


def test_probe_marks_foreign_file_host_and_dedupes_hosts(mirrors):
    index = mirrors()
    dangling = mirrors()
    dangling.add_file(_wheel("demo-pkg", "1.2.3"))
    index.add_redirect_index("demo-pkg", dangling.base, _wheel("demo-pkg", "1.2.3"))
    results = probe_sources(
        ["demo-pkg==1.2.3"],
        total_budget=5,
        check_timeout=2,
        measure_time_limit=0.3,
        pypi_candidates=[_candidate("mirror-a", index.base)],
        pytorch_candidates=[],
    )
    row = results["pypi"][0]
    assert row.usable
    assert row.file_host == dangling.netloc
    assert "files served from abroad" in row.note

    fast = mirrors()
    fast.add_index("demo-pkg", [_wheel("demo-pkg", "1.2.3")])
    fast.add_file(_wheel("demo-pkg", "1.2.3"))
    deduped = probe_sources(
        ["demo-pkg==1.2.3"],
        total_budget=5,
        check_timeout=2,
        measure_time_limit=0.3,
        pypi_candidates=[
            _candidate("first", fast.base),
            _candidate("second", fast.base),
        ],
        pytorch_candidates=[],
    )
    usable = [row for row in deduped["pypi"] if row.usable]
    assert len(usable) == 1
    assert usable[0].name == "first"
    dropped = [row for row in deduped["pypi"] if not row.usable]
    assert any("same file host" in row.note for row in dropped)


def test_probe_ranks_faster_mirror_first_and_drops_dead(mirrors):
    fast = mirrors()
    fast.add_index("demo-pkg", [_wheel("demo-pkg", "1.2.3")])
    fast.add_file(_wheel("demo-pkg", "1.2.3"))
    slow = mirrors()
    slow.add_index("demo-pkg", [_wheel("demo-pkg", "1.2.3")])
    slow.add_file(_wheel("demo-pkg", "1.2.3"), delay=0.12)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    dead_port = sock.getsockname()[1]
    sock.close()

    candidates = [
        _candidate("slow", slow.base),
        _candidate("dead", f"http://127.0.0.1:{dead_port}"),
        _candidate("fast", fast.base),
    ]
    results = probe_sources(
        ["demo-pkg==1.2.3"],
        total_budget=5,
        check_timeout=1,
        measure_time_limit=0.5,
        pypi_candidates=candidates,
        pytorch_candidates=[],
    )
    usable = [row for row in results["pypi"] if row.usable]
    assert [row.name for row in usable] == ["fast", "slow"]
    assert [row.rank for row in usable] == [1, 2]
    dead = next(row for row in results["pypi"] if row.name == "dead")
    assert not dead.usable
    assert "index failed" in dead.note


def test_probe_pytorch_flat_and_index_listings(mirrors):
    flat = mirrors()
    torch_wheel = "torch-2.8.0+cu126-cp312-cp312-manylinux_2_28_x86_64.whl"
    flat.routes["/cu126/"] = lambda _req: (
        200,
        {"Content-Type": "text/html"},
        f'<a href="/files/{torch_wheel}">{torch_wheel}</a>'.encode(),
    )
    flat.add_file(torch_wheel)
    index = mirrors()
    index.routes["/cu126/torch/"] = lambda _req: (
        200,
        {"Content-Type": "text/html"},
        f'<a href="/files/{torch_wheel}">{torch_wheel}</a>'.encode(),
    )
    index.add_file(torch_wheel)
    results = probe_sources(
        [],
        ["torch==2.8.0+cu126"],
        pypi_candidates=[],
        pytorch_candidates=[
            MirrorCandidate(
                "flat",
                "Flat",
                "pytorch",
                f"{flat.base}/{{cuda_tag}}/",
                kind="flat",
            ),
            MirrorCandidate(
                "index",
                "Index",
                "pytorch",
                f"{index.base}/{{cuda_tag}}",
                kind="index",
            ),
        ],
        total_budget=5,
        check_timeout=2,
        measure_time_limit=0.3,
    )
    usable = [row for row in results["pytorch"] if row.usable]
    assert {row.name for row in usable} == {"flat", "index"}
    assert all(row.file_host for row in usable)


def test_managed_source_keeps_link_mode_and_python_install_mirror():
    inherited = {
        "UV_LINK_MODE": "copy",
        "UV_PYTHON_INSTALL_MIRROR": "https://mirror.example/python",
        "UV_INDEX_URL": "https://wrong.example/simple",
    }
    effective = source_environment(resolve_source("china"), inherited)
    assert effective["UV_LINK_MODE"] == "copy"
    assert effective["UV_PYTHON_INSTALL_MIRROR"] == "https://mirror.example/python"
    assert "UV_INDEX_URL" not in effective


def test_network_failure_retries_once_with_next_ranked_source(monkeypatch, tmp_path):
    from mliport.install import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "detect_gpus", lambda: None)

    def fake_execute(argv, cwd, env):
        joined = " ".join(argv)
        if "pip" in argv and "-e" in argv and "mace-torch==" in joined:
            if "first.example" in joined:
                return SimpleNamespace(
                    returncode=1,
                    stdout="",
                    stderr="error sending request for url: network error",
                )
            assert "second.example" in joined
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli, "_run_subprocess", fake_execute)

    def _absent(path=None):
        from mliport.install.venv_contract import VenvState, Verdict

        return VenvState(path=Path(path or "."), verdict=Verdict.ABSENT)

    monkeypatch.setattr(cli, "inspect_target_venv", lambda venv, **k: _absent(venv))
    results = {
        "pypi": [
            ProbeResult(
                "pypi",
                "first",
                "First",
                "https://first.example/simple",
                index_url="https://first.example/simple",
                file_host="first.example",
                speed_bps=1e7,
                listing_seconds=0.1,
                estimated_seconds=1.0,
                usable=True,
                rank=1,
            ),
            ProbeResult(
                "pypi",
                "second",
                "Second",
                "https://second.example/simple",
                index_url="https://second.example/simple",
                file_host="second.example",
                speed_bps=5e6,
                listing_seconds=0.1,
                estimated_seconds=2.0,
                usable=True,
                rank=2,
            ),
        ],
        "pytorch": [
            ProbeResult(
                "pytorch",
                "pt",
                "PT",
                "https://first.example/whl/{cuda_tag}",
                kind="index",
                index_url="https://first.example/whl/{cuda_tag}",
                file_host="first.example",
                speed_bps=1e7,
                listing_seconds=0.1,
                estimated_seconds=1.0,
                usable=True,
                rank=1,
            )
        ],
    }
    monkeypatch.setattr(cli.source_mod, "probe_sources", lambda *a, **k: results)
    captured_sources = []
    orig = cli._execute_plan

    def wrapped(*args, **kwargs):
        captured_sources.append(args[0].source_fallbacks)
        return orig(*args, **kwargs)

    monkeypatch.setattr(cli, "_execute_plan", wrapped)
    rc = cli.main(
        [
            "--engines",
            "mace",
            "--device",
            "cpu",
            "--source",
            "china",
            "--non-interactive",
            "--skip-doctor",
        ]
    )
    assert rc == 0
    assert captured_sources
    assert "second.example" in captured_sources[0]["pypi"][1].pypi_index


def test_one_failed_environment_does_not_stop_the_rest(monkeypatch, tmp_path, capsys):
    from mliport.install import cli
    from mliport.install.venv_contract import VenvState, Verdict

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "detect_gpus", lambda: None)
    monkeypatch.setattr(
        cli,
        "inspect_target_venv",
        lambda venv, **k: VenvState(path=Path(venv), verdict=Verdict.ABSENT),
    )
    executed: list[str] = []

    def fake_run(argv, cwd, env):
        executed.append(" ".join(argv))
        if any("deepmd" in arg for arg in argv) or (
            "pip" in argv
            and "--python" in argv
            and ".venv-dpa" in " ".join(argv)
            and any(arg.startswith("torch==") for arg in argv)
        ):
            return SimpleNamespace(returncode=1, stdout="", stderr="boom")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli, "_run_subprocess", fake_run)
    real_run = cli.subprocess.run

    def fake_subprocess(argv, **kwargs):
        if argv and argv[0] == "git":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return real_run(argv, **kwargs)

    monkeypatch.setattr(cli.subprocess, "run", fake_subprocess)
    rc = cli.main(
        [
            "--engines",
            "mace",
            "dpa",
            "grace",
            "--device",
            "cpu",
            "--source",
            "official",
            "--skip-doctor",
            "--non-interactive",
        ]
    )
    assert rc == 1
    out = capsys.readouterr().out
    assert "Install summary:" in out
    assert "mace" in out and "installed" in out
    assert "grace" in out and "installed" in out
    assert "dpa" in out and "failed" in out
    assert "--engines dpa" in out
    # Remaining steps of the failed dpa environment were skipped.
    assert not any("inventory" in line and ".venv-dpa" in line for line in executed)
    # Other environments still reached their inventory and verify steps.
    assert any(
        "mliport.install.inventory" in line and ".venv-mace" in line
        for line in executed
    )


def test_github_precheck_skips_only_the_blocked_engine(monkeypatch, tmp_path, capsys):
    from mliport.install import cli
    from mliport.install.plan import InstallPlan, InstallStep

    plan = InstallPlan(
        gpu_arch="cpu",
        gpu_cc="",
        source="official",
        python_version="3.12",
        steps=[
            InstallStep(
                stage="pip",
                description="install hyff",
                argv=[
                    "uv",
                    "pip",
                    "install",
                    "hyff @ git+https://github.com/x/y.git@"
                    + "a" * 40
                    + "#subdirectory=z",
                ],
                engine="hyff",
                venv_name=".venv-mace",
            ),
            InstallStep(
                stage="pip",
                description="install mace",
                argv=["uv", "pip", "install", "mace-torch==0.3.17"],
                engine="mace",
                venv_name=".venv-mace",
            ),
        ],
    )

    def fake_run(argv, **kwargs):
        if argv[0] == "git":
            return SimpleNamespace(returncode=128, stdout="", stderr="unreachable")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    skipped = cli._github_precheck(plan, {}, None)
    assert list(skipped) == ["hyff"]
    err = capsys.readouterr().err
    assert "http.https://github.com.proxy http://127.0.0.1:<port>" in err
    assert "--github-mirror <prefix>" in err


def _rewritten(url: str, prefix: str) -> str:
    from mliport.install import cli

    env = {**os.environ, **cli._git_mirror_env(prefix)}
    return subprocess.run(
        ["git", "ls-remote", "--get-url", url],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_github_mirror_rewrites_github_and_leaves_gitlab_alone():
    prefix = "https://ghproxy.example/https://github.com/"
    assert _rewritten("https://github.com/a/b.git", prefix) == f"{prefix}a/b.git"
    calorine = "https://gitlab.com/materials-modeling/calorine.git"
    assert _rewritten(calorine, prefix) == calorine


def test_github_mirror_keeps_git_config_already_in_the_environment():
    from mliport.install import cli

    env = cli._git_mirror_env("https://mirror.example", {"GIT_CONFIG_COUNT": "2"})
    assert env == {
        "GIT_CONFIG_COUNT": "3",
        "GIT_CONFIG_KEY_2": "url.https://mirror.example/.insteadOf",
        "GIT_CONFIG_VALUE_2": "https://github.com/",
    }


def test_plan_without_pypi_pins_still_selects_a_mirror(monkeypatch):
    """NEP alone pins nothing on PyPI, but its dependencies need an index."""
    from mliport.install import cli, sources
    from mliport.install.plan import generate_plan

    checked = []

    def check(candidate, pins, timeout):
        checked.append(list(pins))
        return ProbeResult(
            "pypi",
            candidate.name,
            candidate.label,
            candidate.url,
            index_url=candidate.url,
            file_host=f"{candidate.name}.example",
            usable=candidate.name == "tuna",
        )

    def measure(row, time_limit, max_bytes):
        row.speed_bps, row.estimated_seconds = 1e7, 1.0

    monkeypatch.setattr(sources, "_check_pypi_candidate", check)
    monkeypatch.setattr(sources, "_measure_row", measure)
    seed = generate_plan(
        None, engines=("nep",), source="china", python_version="3.12", device="cpu"
    )
    assert seed.pypi_pins == []

    profile, _detail, _fallbacks = cli._selected_source_and_fallbacks(
        seed, interactive=False
    )

    assert checked[0] == [("numpy", "2.2.6")]
    assert profile.pypi_index == "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"


def test_step_output_is_shown_while_the_step_runs(monkeypatch, tmp_path):
    """A 15-minute download must not look like a hang."""
    from mliport.install import cli

    shown = io.StringIO()
    seen_before_exit = []
    flag = tmp_path / "seen"
    script = (
        "import sys, time, pathlib; "
        "print('Downloading torch', file=sys.stderr, flush=True); "
        "end = time.time() + 10\n"
        "while time.time() < end and not pathlib.Path(sys.argv[1]).exists(): "
        "time.sleep(0.01)\n"
        "sys.exit(0 if pathlib.Path(sys.argv[1]).exists() else 3)"
    )

    class Stream(io.StringIO):
        def write(self, text):
            seen_before_exit.append(text)
            flag.touch()
            return shown.write(text)

    monkeypatch.setattr(cli.sys, "stderr", Stream())
    result = cli._run_subprocess(
        [sys.executable, "-c", script, str(flag)], tmp_path, dict(os.environ)
    )
    assert result.returncode == 0
    assert "Downloading torch" in shown.getvalue()
    assert "Downloading torch" in result.stderr


@pytest.mark.parametrize("order", [("hyff", "mace"), ("mace", "hyff")])
def test_skipped_engine_leaves_the_shared_environment_usable(
    monkeypatch, tmp_path, order
):
    """The first engine owns the venv steps; skipping it must not drop them."""
    from mliport.install import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "detect_gpus", lambda: None)
    ran = []

    def fake_step(argv, cwd, env):
        ran.append(" ".join(argv))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cli, "_run_subprocess", fake_step)
    monkeypatch.setattr(
        cli, "_github_precheck", lambda plan, env, prefix: {"hyff": "unreachable"}
    )
    code = cli.main(
        [
            "--engines",
            *order,
            "--device",
            "cpu",
            "--source",
            "official",
            "--skip-doctor",
            "--non-interactive",
            "--clean",
        ]
    )
    assert code == 1  # hyff is reported as skipped
    assert "rmtree" in ran[0] and ran[0].endswith(".venv-mace")
    assert ran[1].startswith("uv venv") and ".venv-mace" in ran[1]
    assert any("torch==2.8.0+cpu" in line for line in ran)
    assert any("mace-torch==0.3.17" in line for line in ran)
    assert not any("Hyra-results" in line for line in ran)
    inventory = next(line for line in ran if "install.inventory" in line)
    assert "--allow-absent" in inventory and "hyff" in inventory


def test_benchmark_sources_prints_table_and_exits(monkeypatch, capsys):
    from mliport.install import cli

    monkeypatch.setattr(cli, "detect_gpus", lambda: None)
    results = {
        "pypi": [
            ProbeResult(
                "pypi",
                "tuna",
                "TUNA",
                "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple",
                index_url="https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple",
                file_host="mirrors.tuna.tsinghua.edu.cn",
                speed_bps=2e6,
                listing_seconds=0.2,
                estimated_seconds=3.4,
                usable=True,
                rank=1,
            )
        ],
        "pytorch": [],
    }
    monkeypatch.setattr(cli.source_mod, "probe_sources", lambda *a, **k: results)
    assert (
        cli.main(["--benchmark-sources", "--engines", "grace", "--device", "cpu"]) == 0
    )
    out = capsys.readouterr().out
    assert "Mirror" in out and "TUNA" in out
    assert "mirrors.tuna.tsinghua.edu.cn" in out
    assert "2.00 MB/s" in out


def test_planner_and_doctor_share_hardware_verification_field():
    from mliport.doctor import _gpu_architecture_evidence
    from mliport.install.hardware import GpuInfo
    from mliport.install.plan import generate_plan

    v100 = GpuInfo(
        name="V100",
        cc_major=7,
        cc_minor=0,
        driver_version="580",
        vram_mib=16384,
    )
    plan = generate_plan([v100], ["mace"], device="cuda", verify=False)
    assert not any("not yet verified" in w for w in plan.warnings)
    assert any("verified on real mliport hardware" in w for w in plan.warnings)
    doctor_value, doctor_status = _gpu_architecture_evidence("mace", 7, 0)
    assert doctor_status == "ok"
    assert "verified on real mliport hardware" in doctor_value


def test_uv_cache_hint_when_filesystems_differ(tmp_path):
    from mliport.install import cli

    other = Path("/proc")  # different filesystem from tmp_path's /tmp or /home
    hint = cli._uv_cache_fs_hint(
        tmp_path, {"UV_CACHE_DIR": str(other / "nonexistent-cache")}
    )
    assert hint is None or "UV_CACHE_DIR" in hint
    if other.stat().st_dev != tmp_path.stat().st_dev:
        assert hint is not None
        assert str(tmp_path / ".uv-cache") in hint

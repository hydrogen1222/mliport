# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Python-native mliport installer entry point.

This is the thin-but-complete CLI behind ``scripts/install_mliport.sh``.  It is
responsible for argument parsing, GPU detection, source selection/benchmarking,
plan generation, dry-run rendering, and (optionally) execution — with
``shell=False`` throughout.

The shell wrapper only ensures ``uv`` exists and selects a Python 3.10–3.13
interpreter for this module (so it does not depend on the system ``python3``).
"""

from __future__ import annotations

import argparse
import codecs
import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from threading import Thread
from typing import TextIO
from urllib.parse import urlsplit

from mliport.install import sources as source_mod
from mliport.install.compatibility import ALL_BACKENDS, BackendSpec
from mliport.install.hardware import detect_gpus
from mliport.install.launcher import launcher_path
from mliport.install.plan import (
    InstallPlan,
    InstallPlanError,
    InstallStep,
    generate_plan,
    normalize_engines,
    render_plan_shell,
    retarget_step_source,
)
from mliport.install.sources import (
    CHINA_SOURCE_CHOICES,
    SOURCE_PROFILES,
    ProbeResult,
    SourceProfile,
    format_probe_table,
    resolve_source,
    source_environment,
    source_environment_summary,
)
from mliport.install.venv_contract import (
    backend_for_venv,
    incompatible_message,
    inspect_target_venv,
    reuse_message,
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mliport-install",
        description="Install mliport engines into isolated environments.",
    )
    p.add_argument(
        "--engines",
        nargs="+",
        # NEP is opt-in: its native runtime additionally needs a separately
        # built gpumd binary, so it is not part of the default "all backends"
        # install (see docs/backends/nep.md).
        default=["uma", "mace", "dpa", "grace"],
        help=(
            "Engines to install (default: uma mace dpa grace; add `nep` "
            "explicitly). Accepts the documented space-separated form "
            "(`--engines mace dpa grace uma`) and the comma-separated form "
            "(`--engines mace,dpa,grace,uma`)."
        ),
    )
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Target device (default: auto).",
    )
    p.add_argument(
        "--source",
        default="auto",
        choices=list(SOURCE_PROFILES),
        help=(
            "Package source profile. 'china' measures mainland mirrors and "
            "selects the fastest (default: auto -> official)."
        ),
    )
    p.add_argument(
        "--non-interactive",
        action="store_true",
        help=(
            "Never prompt for source selection; 'china' takes the fastest "
            "measured mirror. Non-terminal input is always non-interactive."
        ),
    )
    p.add_argument(
        "--benchmark-sources",
        action="store_true",
        help="Measure the mainland mirrors for this plan, print the table and exit.",
    )
    p.add_argument(
        "--github-mirror",
        default=None,
        metavar="PREFIX",
        help=(
            "URL prefix that replaces https://github.com/ for child git "
            "processes only (url.<PREFIX>.insteadOf), for example "
            "https://<proxy>/https://github.com/. GitLab is not rewritten."
        ),
    )
    p.add_argument(
        "--python",
        default="3.12",
        help=(
            "Python version for the isolated venvs. It must satisfy every "
            "requested backend's requires-python (for example UMA needs "
            ">=3.11); an incompatible combination fails closed before "
            "anything is installed."
        ),
    )
    p.add_argument(
        "--clean",
        action="store_true",
        help="Remove each target venv before recreating it.",
    )
    p.add_argument(
        "--skip-doctor",
        action="store_true",
        help="Do not append doctor verify steps to the plan.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan without executing anything.",
    )
    return p


def normalize_engine_args(value: str | list[str] | tuple[str, ...]) -> list[str]:
    """Flatten comma- and/or space-separated engine arguments.

    argparse gives a list for the documented space-separated form; the
    historical comma-separated form arrives as one string.  Both (and a
    mixture) are accepted.
    """
    chunks = [value] if isinstance(value, str) else list(value)
    engines = [engine.strip() for chunk in chunks for engine in str(chunk).split(",")]
    return [engine for engine in engines if engine]


def _can_prompt_for_source() -> bool:
    """Return whether stdin is an interactive terminal.

    Checking only stdin is intentional: users may redirect the dry-run output
    to a file while still selecting a source from their terminal. Pipelines,
    CI jobs, and closed stdin must never block waiting for an answer.
    """
    try:
        return bool(sys.stdin.isatty())
    except (AttributeError, OSError):
        return False


def _prompt_china_source(
    input_fn: Callable[[str], str] | None = None,
) -> str:
    """Prompt for one of the numbered China mirror profiles.

    Kept for callers of the historical explicit profile menu. The measured
    ``--source china`` selection uses :func:`_prompt_measured_sources`.
    """
    if input_fn is None:
        input_fn = input

    print("[mliport] Select download source / 请选择下载源:", file=sys.stderr)
    for index, name in enumerate(CHINA_SOURCE_CHOICES, start=1):
        profile = resolve_source(name)
        default = " [default / 默认]" if index == 1 else ""
        print(f"  {index}) {profile.label}{default}", file=sys.stderr)
    print(
        "[mliport] Choices 1-4 use Aliyun for PyTorch wheels and select the "
        "PyPI mirror; choice 5 uses the official PyTorch index.",
        file=sys.stderr,
    )

    while True:
        try:
            print(
                "[mliport] Choice / 选择 [1-5] (default 1): ",
                end="",
                file=sys.stderr,
                flush=True,
            )
            answer = input_fn("").strip()
        except (EOFError, KeyboardInterrupt) as exc:
            raise InstallPlanError("Source selection cancelled.") from exc
        if answer == "":
            return CHINA_SOURCE_CHOICES[0]
        try:
            index = int(answer)
        except ValueError:
            index = 0
        if 1 <= index <= len(CHINA_SOURCE_CHOICES):
            return CHINA_SOURCE_CHOICES[index - 1]
        print(f"[mliport] Invalid choice {answer!r}; enter 1-5.", file=sys.stderr)


def _usable_rows(
    results: dict[str, list[ProbeResult]], channel: str
) -> list[ProbeResult]:
    return [
        row for row in results.get(channel, []) if row.usable and row.rank is not None
    ]


def _prompt_measured_sources(
    results: dict[str, list[ProbeResult]],
    input_fn: Callable[[str], str] | None = None,
) -> tuple[ProbeResult | None, ProbeResult | None]:
    """Print the probe table and let Enter accept the fastest per channel."""
    if input_fn is None:
        input_fn = input
    pypi = _usable_rows(results, "pypi")
    torch = _usable_rows(results, "pytorch")
    print("[mliport] Source benchmark / 下载源测速:", file=sys.stderr)
    print(format_probe_table(results), file=sys.stderr)
    while True:
        try:
            print(
                "[mliport] Press Enter to accept the fastest source for each "
                "channel (or pypi=N, pytorch=M): ",
                end="",
                file=sys.stderr,
                flush=True,
            )
            answer = input_fn("").strip()
        except (EOFError, KeyboardInterrupt) as exc:
            raise InstallPlanError("Source selection cancelled.") from exc
        chosen = {
            "pypi": pypi[0] if pypi else None,
            "pytorch": torch[0] if torch else None,
        }
        if answer == "":
            return chosen["pypi"], chosen["pytorch"]
        ok = True
        parts = [part.strip() for part in answer.split(",") if part.strip()]
        for part in parts:
            if "=" in part:
                key, value = part.split("=", 1)
                key = key.strip().lower()
            else:
                key, value = "", part.strip()
            if key not in {"pypi", "pytorch", ""} or not value.isdigit():
                ok = False
                break
            if key == "":
                # A bare number is unambiguous only when one channel is active;
                # otherwise it selects the rank on both channels.
                if not pypi and not torch:
                    ok = False
                    break
                targets = [c for c in ("pypi", "pytorch") if chosen[c] is not None]
            else:
                targets = [key]
            for target in targets:
                available = pypi if target == "pypi" else torch
                index = int(value)
                if not (1 <= index <= len(available)):
                    ok = False
                    break
                chosen[target] = available[index - 1]
            if not ok:
                break
        if not ok:
            print(f"[mliport] Invalid choice {answer!r}.", file=sys.stderr)
            continue
        return chosen["pypi"], chosen["pytorch"]


def _selected_source_and_fallbacks(
    plan: InstallPlan,
    *,
    interactive: bool,
    input_fn: Callable[[str], str] | None = None,
    stream=None,
) -> tuple[SourceProfile, dict[str, str], dict[str, list[SourceProfile]]]:
    """Probe mirrors for a ``--source china`` plan and pick profiles."""
    if stream is None:
        stream = sys.stderr
    results = source_mod.probe_sources(plan.pypi_pins, plan.torch_pins)
    pypi_rows = _usable_rows(results, "pypi")
    torch_rows = _usable_rows(results, "pytorch")
    if not pypi_rows:
        raise InstallPlanError(
            "No usable PyPI mirror found for the pinned packages "
            f"({', '.join(plan.pypi_pins) or source_mod.PROBE_PIN_WITHOUT_PINS}). "
            "Re-run with --source official or choose an explicit profile."
        )
    if plan.torch_pins and not torch_rows:
        raise InstallPlanError(
            "No usable PyTorch wheel mirror found for the pinned wheels "
            f"({', '.join(plan.torch_pins)}). Re-run with --source official "
            "or choose an explicit profile."
        )
    if interactive:
        selected_pypi, selected_torch = _prompt_measured_sources(results)
    else:
        selected_pypi = pypi_rows[0] if pypi_rows else None
        selected_torch = torch_rows[0] if torch_rows else None
    details = []
    if selected_pypi is not None:
        details.append(f"PyPI {selected_pypi.label} ({selected_pypi.file_host})")
    if selected_torch is not None:
        details.append(f"PyTorch {selected_torch.label} ({selected_torch.file_host})")
    if not interactive:
        print(f"[mliport] Selected source: {', '.join(details)}")
    profile = source_mod.profile_from_probe(selected_pypi, selected_torch)

    def _ranked_others(rows: list[ProbeResult], selected: ProbeResult | None):
        return [row for row in rows if row is not selected]

    pypi_order = ([selected_pypi] if selected_pypi else []) + _ranked_others(
        pypi_rows, selected_pypi
    )
    torch_order = ([selected_torch] if selected_torch else []) + _ranked_others(
        torch_rows, selected_torch
    )
    pypi_profiles = [
        source_mod.profile_from_probe(row, selected_torch) for row in pypi_order
    ]
    torch_profiles = [
        source_mod.profile_from_probe(selected_pypi, row) for row in torch_order
    ]
    detail: dict[str, str] = {}
    if selected_pypi is not None:
        detail["pypi"] = (
            f"{selected_pypi.label} ({selected_pypi.index_url}, "
            f"file host {selected_pypi.file_host})"
        )
    if selected_torch is not None:
        detail["pytorch"] = (
            f"{selected_torch.label} ({selected_torch.url_template}, "
            f"file host {selected_torch.file_host})"
        )
    fallbacks = {
        "pypi": pypi_profiles,
        "pytorch": torch_profiles,
    }
    return profile, detail, fallbacks


def _venv_steps(
    plan: InstallPlan,
) -> list[tuple[str, tuple[BackendSpec, ...]]]:
    """``(venv path, owning backends)`` for every environment in the plan."""
    targets: list[tuple[str, tuple[BackendSpec, ...]]] = []
    seen: set[str] = set()
    for step in plan.steps:
        if step.stage != "venv":
            continue
        # The venv path is the last argument of `uv venv --python X <path>`.
        try:
            venv = step.argv[-1]
        except IndexError:  # pragma: no cover - the plan always carries a path
            continue
        if venv in seen:
            continue
        seen.add(venv)
        owners = backend_for_venv(venv)
        if owners:
            targets.append((venv, owners))
    return targets


def _check_existing_venvs(plan: InstallPlan, python_version: str) -> int:
    """Apply the existing-environment contract before any step runs.

    Returns ``0`` when every target is absent or reusable, ``2`` when at least
    one is incompatible (nothing is executed in that case).
    """
    refused = False
    for venv, owners in _venv_steps(plan):
        backend = owners[0]
        state = inspect_target_venv(
            Path(venv), backend=backend, python_version=python_version
        )
        if state.refused:
            print(f"[mliport] ERROR: {incompatible_message(state)}", file=sys.stderr)
            refused = True
        elif state.reusable:
            print(f"[mliport] {reuse_message(state, backend=backend, owners=owners)}")
            # A reused environment is announced as reused, not "Create ...".
            labels = " + ".join(dict.fromkeys(item.label for item in owners))
            for step in plan.steps:
                if step.stage == "venv" and step.argv[-1] == venv:
                    step.description = f"Reuse existing {venv} for {labels}"
    return 2 if refused else 0


def _git_mirror_env(
    prefix: str | None, env: Mapping[str, str] | None = None
) -> dict[str, str]:
    """``GIT_CONFIG_*`` entries that send ``github.com`` URLs to ``prefix``.

    Only GitHub is rewritten: a GitHub mirror does not serve GitLab projects,
    so mapping ``gitlab.com`` onto the same prefix would ask the mirror for a
    repository that is not there. Entries already present in ``env`` are kept.
    """
    if not prefix:
        return {}
    base = prefix if prefix.endswith("/") else f"{prefix}/"
    present = str((env or {}).get("GIT_CONFIG_COUNT", "")).strip()
    index = int(present) if present.isdigit() else 0
    return {
        "GIT_CONFIG_COUNT": str(index + 1),
        f"GIT_CONFIG_KEY_{index}": f"url.{base}.insteadOf",
        f"GIT_CONFIG_VALUE_{index}": "https://github.com/",
    }


def _git_requirement_url(arg: str) -> str | None:
    match = re.search(r"git\+(https?://\S+)", arg)
    if not match:
        return None
    url = match.group(1).split("#", 1)[0]
    return re.sub(r"@[0-9a-f]{40}$", "", url)


def _github_precheck(
    plan: InstallPlan, env: dict[str, str], mirror_prefix: str | None
) -> dict[str, str]:
    """Run ``git ls-remote`` for every git+ dependency before the first step.

    Returns a mapping of engine -> skip reason for engines whose repository
    could not be reached. Engines without a git dependency are untouched.
    """
    requirements: dict[str, list[str]] = {}
    for step in plan.steps:
        if not step.engine:
            continue
        for arg in step.argv:
            url = _git_requirement_url(arg)
            if url is not None:
                bucket = requirements.setdefault(step.engine, [])
                if url not in bucket:
                    bucket.append(url)
    skipped: dict[str, str] = {}
    git_env = dict(env)
    git_env.update(_git_mirror_env(mirror_prefix, git_env))
    for engine, urls in requirements.items():
        for url in urls:
            reason = ""
            try:
                result = subprocess.run(
                    ["git", "ls-remote", url],
                    cwd=Path.cwd(),
                    env=git_env,
                    shell=False,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if result.returncode != 0:
                    reason = (
                        getattr(result, "stderr", "") or ""
                    ).strip() or f"git ls-remote exited {result.returncode}"
            except Exception as exc:  # noqa: BLE001 - network failure reasons
                reason = str(exc)
            if not reason:
                continue
            skipped[engine] = f"git repository unreachable: {reason.splitlines()[-1]}"
            host = urlsplit(url).hostname or "github.com"
            print(
                f"[mliport] ERROR: git repository check failed for {engine} "
                f"({url}): {reason.splitlines()[-1]}",
                file=sys.stderr,
            )
            ways_out = [
                f"a proxy for {host} only: git config --global "
                f"http.https://{host}.proxy http://127.0.0.1:<port>"
            ]
            if host == "github.com":
                ways_out.append(
                    "--github-mirror <prefix> (passed to git for child "
                    "processes only via url.<prefix>.insteadOf)"
                )
            print(
                f"[mliport] Skipping engine {engine}. Ways out:\n"
                + "\n".join(
                    f"  {number}) {text}" for number, text in enumerate(ways_out, 1)
                ),
                file=sys.stderr,
            )
            break
    return skipped


def _with_environment_steps_of(
    original: InstallPlan, reduced: InstallPlan
) -> list[InstallStep]:
    """Steps of ``reduced`` with the ``--clean`` and venv wording of ``original``."""
    cleaning = {s.venv_name: s for s in original.steps if s.stage == "clean"}
    creating = {s.venv_name: s for s in original.steps if s.stage == "venv"}
    steps: list[InstallStep] = []
    for step in reduced.steps:
        if step.stage == "venv":
            if step.venv_name in cleaning:
                clean = cleaning[step.venv_name]
                clean.engine = step.engine  # its first owner may be the skipped one
                steps.append(clean)
            step.description = creating[step.venv_name].description
        steps.append(step)
    return steps


_NETWORK_ERROR_HINTS = (
    "network",
    "dns",
    "name or service not known",
    "temporary failure in name resolution",
    "failed to download",
    "error sending request",
    "connection refused",
    "connection reset",
    "timed out",
    "timeout",
    "could not resolve",
    "no route to host",
    "unexpected eof",
    "ssl",
    "tls",
    "proxy",
    "http request failed",
    "http error",
)


def _is_network_error(result) -> bool:
    if getattr(result, "returncode", 1) == 0:
        return False
    text = " ".join(
        str(getattr(result, name, "") or "") for name in ("stdout", "stderr")
    ).lower()
    return any(hint in text for hint in _NETWORK_ERROR_HINTS)


#: Output kept per step for the network-failure check; the rest is only shown.
_KEPT_OUTPUT_BYTES = 64 * 1024


def _output_channel(stream: TextIO) -> tuple[int, int]:
    """``(read_fd, write_fd)`` for a child's stderr.

    uv draws its download progress only on a terminal, so a pseudo-terminal of
    the same size is used when ours is one.
    """
    if os.name == "posix" and stream.isatty():
        try:
            import fcntl  # noqa: PLC0415
            import pty  # noqa: PLC0415
            import termios  # noqa: PLC0415

            read_fd, write_fd = pty.openpty()
            size = fcntl.ioctl(stream.fileno(), termios.TIOCGWINSZ, b"\0" * 8)
            fcntl.ioctl(write_fd, termios.TIOCSWINSZ, size)
            return read_fd, write_fd
        except (ImportError, OSError, ValueError):
            pass
    return os.pipe()


def _run_subprocess(argv: list[str], cwd: Path, env: dict[str, str]):
    """Run one step, showing its output as it appears.

    stdout is inherited. stderr is copied to ours while the step runs and its
    tail is returned as ``stderr``, which is what the retry decision reads.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    read_fd, write_fd = _output_channel(sys.stderr)
    tail = bytearray()
    decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def forward() -> None:
        while True:
            try:
                block = os.read(read_fd, 4096)
            except OSError:  # a closed pseudo-terminal ends with EIO
                return
            if not block:
                return
            sys.stderr.write(decoder.decode(block))
            sys.stderr.flush()
            tail.extend(block)
            del tail[:-_KEPT_OUTPUT_BYTES]

    reader = Thread(target=forward, daemon=True)
    reader.start()
    try:
        result = subprocess.run(
            argv, cwd=cwd, env=env, shell=False, check=False, stderr=write_fd
        )
    finally:
        os.close(write_fd)
        # A grandchild that outlives the step may hold the channel open.
        reader.join(timeout=5)
        if not reader.is_alive():
            os.close(read_fd)
    result.stderr = tail.decode("utf-8", errors="replace")
    return result


def _replace_channel_profile(
    current: SourceProfile,
    channel: str,
    candidate: SourceProfile,
) -> SourceProfile:
    if channel == "pypi":
        return SourceProfile(
            name="china",
            label=candidate.label,
            pypi_index=candidate.pypi_index,
            pypi_extra_index=current.pypi_extra_index,
            pytorch_index=current.pytorch_index,
            pytorch_find_links=current.pytorch_find_links,
        )
    return SourceProfile(
        name="china",
        label=candidate.label,
        pypi_index=current.pypi_index,
        pypi_extra_index=current.pypi_extra_index,
        pytorch_index=candidate.pytorch_index,
        pytorch_find_links=candidate.pytorch_find_links,
    )


def _uv_cache_fs_hint(repo: Path, env: dict[str, str]) -> str | None:
    cache = env.get("UV_CACHE_DIR")
    if not cache:
        xdg = env.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        cache = str(Path(xdg) / "uv")
    try:
        cache_path = Path(cache)
        probe = cache_path
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        if probe.stat().st_dev != repo.stat().st_dev:
            return (
                f"uv cache {cache_path} and repository {repo} are on different "
                f"filesystems; set UV_CACHE_DIR={repo / '.uv-cache'} to avoid "
                "copying each wheel."
            )
    except OSError:
        return None
    return None


def _retry_command(engine: str, args: argparse.Namespace) -> str:
    parts = [
        "./scripts/install_mliport.sh",
        "--engines",
        engine,
        "--device",
        args.device,
        "--source",
        args.source,
        "--python",
        args.python,
    ]
    if args.clean:
        parts.append("--clean")
    if args.skip_doctor:
        parts.append("--skip-doctor")
    if args.non_interactive:
        parts.append("--non-interactive")
    if args.github_mirror:
        parts.extend(["--github-mirror", args.github_mirror])
    return shlex.join(parts)


def _format_install_summary(rows: list[dict[str, str]]) -> str:
    headers = ("engine", "status", "reason", "retry command")
    widths = [
        max(len(headers[0]), max((len(r["engine"]) for r in rows), default=0)),
        max(len(headers[1]), max((len(r["status"]) for r in rows), default=0)),
        max(len(headers[2]), max((len(r["reason"]) for r in rows), default=0)),
    ]
    lines = [
        "[mliport] Install summary:",
        "  " + f"{headers[0]:<{widths[0]}}  {headers[1]:<{widths[1]}}  "
        f"{headers[2]:<{widths[2]}}  {headers[3]}",
    ]
    for row in rows:
        lines.append(
            "  " + f"{row['engine']:<{widths[0]}}  {row['status']:<{widths[1]}}  "
            f"{row['reason']:<{widths[2]}}  {row['retry']}"
        )
    return "\n".join(lines)


def _execute_plan(
    plan: InstallPlan,
    *,
    args: argparse.Namespace,
    engine_list: list[str],
    env: dict[str, str],
    skipped: dict[str, str],
) -> tuple[int, dict[str, dict[str, str]]]:
    cwd = Path.cwd()
    engine_by_venv: dict[str, list[str]] = {}
    for engine in engine_list:
        backend = ALL_BACKENDS.get(engine)
        if backend is not None:
            engine_by_venv.setdefault(backend.venv_name, []).append(engine)

    status: dict[str, dict[str, str]] = {
        engine: {
            "engine": engine,
            "status": "installed",
            "reason": "-",
            "retry": "-",
        }
        for engine in engine_list
    }
    for engine, reason in skipped.items():
        if engine in status:
            status[engine] = {
                "engine": engine,
                "status": "skipped",
                "reason": reason,
                "retry": _retry_command(engine, args),
            }

    active_profile: SourceProfile | None = None
    fallback_lists = plan.source_fallbacks or {}
    if fallback_lists.get("pypi") or fallback_lists.get("pytorch"):
        pypi_first = (fallback_lists.get("pypi") or [None])[0]
        torch_first = (fallback_lists.get("pytorch") or [None])[0]

        def _field(profile: SourceProfile | None, name: str):
            return getattr(profile, name) if profile is not None else None

        active_profile = SourceProfile(
            name="china",
            label="selected",
            pypi_index=_field(pypi_first, "pypi_index"),
            pytorch_index=_field(torch_first, "pytorch_index"),
            pytorch_find_links=_field(torch_first, "pytorch_find_links"),
        )
    active_index = {"pypi": 0, "pytorch": 0}

    failed_envs: set[str] = set()
    git_env = _git_mirror_env(args.github_mirror, env)

    for index, step in enumerate(plan.steps):
        if step.engine in skipped:
            continue
        if step.venv_name and step.venv_name in failed_envs:
            continue
        step_env = dict(env)
        step_env.update(step.env)
        step_env.update(git_env)
        if step.stage == "inventory":
            step_env["MLIPORT_INSTALL_SOURCE"] = json.dumps(
                plan.source_detail or {"profile": plan.source}, sort_keys=True
            )
        print(f"[mliport] [{step.stage}] {step.description}")
        result = _run_subprocess(step.argv, cwd, step_env)
        if result.returncode == 0:
            continue

        # One retry with the next-ranked source on a network failure.
        retried = False
        if (
            step.source_kind in {"package", "torch"}
            and _is_network_error(result)
            and active_profile is not None
        ):
            channel = "pypi" if step.source_kind == "package" else "pytorch"
            candidates = fallback_lists.get(
                "pypi" if channel == "pypi" else "pytorch", []
            )
            next_index = active_index[channel] + 1
            if next_index < len(candidates):
                next_profile = candidates[next_index]
                active_index[channel] = next_index
                active_profile = _replace_channel_profile(
                    active_profile, channel, next_profile
                )
                plan.source_detail[channel] = (
                    f"{getattr(next_profile, 'pypi_index', None) or getattr(next_profile, 'pytorch_index', None) or getattr(next_profile, 'pytorch_find_links', '')} "
                    f"(retried, {next_profile.label})"
                )
                print(
                    f"[mliport] Network failure; retrying with next-ranked "
                    f"{'PyPI' if channel == 'pypi' else 'PyTorch'} source: "
                    f"{next_profile.label}",
                    file=sys.stderr,
                )
                for future in plan.steps[index:]:
                    if future.source_kind == step.source_kind:
                        retarget_step_source(future, active_profile)
                result = _run_subprocess(step.argv, cwd, step_env)
                retried = result.returncode == 0

        if result.returncode == 0 and retried:
            continue
        if result.returncode == 0:
            continue

        reason = f"step failed: {step.description} (exit {result.returncode})"
        failed_envs.add(step.venv_name)
        for engine in engine_by_venv.get(step.venv_name, [step.engine]):
            if engine in skipped or status[engine]["status"] == "skipped":
                continue
            status[engine] = {
                "engine": engine,
                "status": "failed",
                "reason": reason,
                "retry": _retry_command(engine, args),
            }
        print(
            f"[mliport] FAILED: {step.description} (exit {result.returncode})",
            file=sys.stderr,
        )

    rows = [status[engine] for engine in engine_list]
    print(_format_install_summary(rows))
    failed = any(row["status"] != "installed" for row in rows)
    return (1 if failed else 0), status


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    # GPU detection is done in Python so multi-GPU is handled correctly.
    gpus = detect_gpus()
    if gpus:
        for g in gpus:
            print(
                f"[mliport] GPU: {g.name} (CC {g.compute_capability}, {g.vram_mib} MiB)"
            )
    else:
        print("[mliport] No NVIDIA GPU detected (nvidia-smi unavailable).")

    try:
        engine_list = normalize_engines(normalize_engine_args(args.engines))
        if args.benchmark_sources:
            seed = generate_plan(
                gpus=gpus,
                engines=engine_list,
                source=args.source,
                python_version=args.python,
                device=args.device,
                clean=args.clean,
                verify=not args.skip_doctor,
            )
            results = source_mod.probe_sources(seed.pypi_pins, seed.torch_pins)
            print(format_probe_table(results))
            return 0

        effective_source: str | SourceProfile = args.source
        selected_profile: SourceProfile | None = None
        source_detail: dict[str, str] = {}
        source_fallbacks: dict[str, list[SourceProfile]] = {}
        if args.source == "china":
            seed = generate_plan(
                gpus=gpus,
                engines=engine_list,
                source="china",
                python_version=args.python,
                device=args.device,
                clean=args.clean,
                verify=not args.skip_doctor,
            )
            interactive = _can_prompt_for_source() and not args.non_interactive
            selected_profile, source_detail, source_fallbacks = (
                _selected_source_and_fallbacks(seed, interactive=interactive)
            )
            effective_source = selected_profile

        plan = generate_plan(
            gpus=gpus,
            engines=engine_list,
            source=effective_source,
            python_version=args.python,
            device=args.device,
            clean=args.clean,
            verify=not args.skip_doctor,
        )
        if selected_profile is not None:
            plan.source_detail = source_detail
            plan.source_fallbacks = source_fallbacks
    except InstallPlanError as e:
        print(f"[mliport] ERROR: {e}", file=sys.stderr)
        return 2

    for w in plan.warnings:
        print(f"[mliport] WARNING: {w}", file=sys.stderr)

    effective_profile = (
        selected_profile
        if selected_profile is not None
        else resolve_source(args.source)
    )
    env = source_environment(effective_profile, os.environ)
    for setting in source_environment_summary(effective_profile, env):
        print(f"[mliport] Effective custom source environment: {setting}")
    cache_hint = _uv_cache_fs_hint(Path.cwd(), env)
    if cache_hint:
        print(f"[mliport] note: {cache_hint}")

    # Existing-environment contract (fail closed unless --clean): a compatible
    # venv is reused, an incompatible one is refused before any step runs.
    if not args.clean:
        refused = _check_existing_venvs(plan, args.python)
        if refused:
            return refused

    if args.dry_run:
        print()
        print(render_plan_shell(plan))
        for engine in engine_list:
            print(
                f"[mliport] [launcher] would create "
                f"{launcher_path(engine.strip(), Path.cwd())}"
            )
        return 0

    skipped = _github_precheck(plan, env, args.github_mirror)
    if skipped:
        # Plan again instead of deleting steps: in a shared environment the
        # first engine also owns the venv, constraint and framework steps that
        # the remaining engine needs.
        remaining = [engine for engine in engine_list if engine not in skipped]
        if remaining:
            reduced = generate_plan(
                gpus=gpus,
                engines=remaining,
                source=effective_source,
                python_version=args.python,
                device=args.device,
                clean=False,
                verify=not args.skip_doctor,
            )
            plan.steps = _with_environment_steps_of(plan, reduced)
        else:
            plan.steps = []

    failures, engine_status = _execute_plan(
        plan,
        args=args,
        engine_list=engine_list,
        env=env,
        skipped=skipped,
    )
    from mliport.install.launcher import create_launchers  # noqa: PLC0415

    installed = [
        engine
        for engine in engine_list
        if engine_status[engine]["status"] == "installed"
    ]
    for launcher in create_launchers(installed, Path.cwd()):
        print(f"[mliport] [launcher] created {launcher}")
    return failures


if __name__ == "__main__":
    raise SystemExit(main())

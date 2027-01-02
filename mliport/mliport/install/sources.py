# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Source profiles — where to download packages from.

PyPI packages (fairchem-core, mace-torch, deepmd-kit, tensorflow, …) and
PyTorch CUDA wheels are handled through **separate** channels.  The installer
never touches the user's ``~/.config/uv/uv.toml``; it sets ``UV_NO_CONFIG=1``
and passes index/find-links through CLI flags / environment variables.

Source profiles:

    ``auto``
        Resolves to ``official`` (lightweight connectivity probing is
        explicitly out of scope for now).
    ``official``
        PyPI: pypi.org.  PyTorch: download.pytorch.org.
    ``china``
        Interactive China-mirror alias in the CLI (TUNA is the deterministic
        default for non-interactive callers).  The explicit ``china-*``
        profiles select TUNA, Aliyun, USTC, or Tencent Cloud for PyPI.
        PyTorch wheels use mirrors.aliyun.com via ``--find-links``, because
        that mirror is a flat HTML listing, not a PEP 503 /simple/ registry.
    ``offline``
        No network at all.  Uses ``uv pip install --offline`` so only the
        local uv/pip cache is consulted.  No install command may contain a URL.
    ``custom``
        The user supplies ``UV_INDEX_URL`` / ``UV_EXTRA_INDEX_URL`` /
        ``UV_FIND_LINKS`` etc. via the environment.  The installer passes them
        through unchanged and does not add its own index overrides.
"""

from __future__ import annotations

import html
import re
import time
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event, Thread
from urllib.parse import quote, unquote, urljoin, urlsplit

from packaging.utils import canonicalize_name

_UV_NETWORK_CACHE_ENV = frozenset(
    {
        "UV_CACHE_DIR",
        "UV_NO_CACHE",
        "UV_NATIVE_TLS",
        "UV_SYSTEM_CERTS",
        "UV_HTTP_TIMEOUT",
        "UV_HTTP_CONNECT_TIMEOUT",
        "UV_HTTP_RETRIES",
        "UV_CONCURRENT_DOWNLOADS",
        "UV_NO_PROGRESS",
        # §2.10: managed profiles used to strip these, so the uv cache and
        # interpreter-install hints users set had no effect.
        "UV_LINK_MODE",
        "UV_PYTHON_INSTALL_MIRROR",
        "PIP_CERT",
        "PIP_CLIENT_CERT",
    }
)


def source_environment(
    profile: SourceProfile, inherited: Mapping[str, str]
) -> dict[str, str]:
    """Apply source policy without changing the caller's environment.

    Preserve proxy/certificate settings and ordinary process variables. Only
    custom profiles inherit uv resolver settings; unknown UV_* settings are
    removed for managed profiles so future source knobs cannot bypass policy.
    Offline uses the uv cache only, without inherited remote find-links.
    """
    env = dict(inherited)
    if profile.name != "custom":
        env = {
            key: value
            for key, value in env.items()
            if not key.startswith(("UV_", "PIP_")) or key in _UV_NETWORK_CACHE_ENV
        }
    env.update(profile.env)
    env["UV_NO_CONFIG"] = "1"
    if profile.offline:
        env["UV_OFFLINE"] = "1"
        env["UV_PYTHON_DOWNLOADS"] = "never"
    return env


def source_environment_summary(
    profile: SourceProfile, env: Mapping[str, str]
) -> list[str]:
    """Show custom resolver settings without exposing credentials or URL paths."""
    if profile.name != "custom":
        return []
    lines = []
    for key, value in sorted(env.items()):
        if not key.startswith(("UV_", "PIP_")):
            continue
        # Paths, query strings and userinfo may all contain secrets. Only
        # disclose remote source origins; retain no other arbitrary values.
        origins = []
        for token in re.findall(r"https?://[^\s]+", value):
            try:
                parsed = urlsplit(token)
                if parsed.hostname:
                    origins.append(f"{parsed.scheme}://{parsed.hostname}/[redacted]")
            except ValueError:
                pass
        lines.append(f"{key}=" + (", ".join(origins) if origins else "[configured]"))
    return lines


@dataclass(frozen=True)
class SourceProfile:
    """One package source configuration.

    Attributes:
        name: Machine-readable key (``"official"``, ``"china"`` …).
        label: Human-readable label.
        pypi_index: PyPI index URL for ordinary packages (``None`` = default).
        pypi_extra_index: Optional extra PyPI index.
        pytorch_index: PyTorch CUDA wheel index URL (``None`` = use
            ``download.pytorch.org/whl/{cuda_tag}``).
        pytorch_find_links: Flat HTML mirror for PyTorch wheels
            (``None`` = no find-links).  Used for Aliyun.
        offline: If ``True``, every install step must use uv's ``--offline``
            flag and no command may contain a URL.
        env: Environment variables to set during installation.
    """

    name: str
    label: str
    pypi_index: str | None = None
    pypi_extra_index: str | None = None
    pytorch_index: str | None = None
    pytorch_find_links: str | None = None
    offline: bool = False
    env: dict[str, str] = field(default_factory=dict)


# Official PyTorch CUDA index template.  ``{cuda_tag}`` is substituted with
# the channel name (``cu126``, ``cu128`` …).
_PYTORCH_OFFICIAL = "https://download.pytorch.org/whl/{cuda_tag}"
# Aliyun PyTorch flat mirror.  ``{cuda_tag}`` is substituted the same way.
_PYTORCH_ALIYUN = "https://mirrors.aliyun.com/pytorch-wheels/{cuda_tag}/"

# Ordered choices shown by ``--source china`` in an interactive terminal.
# Keep the stable, long-standing TUNA profile first so non-interactive callers
# and an empty menu response preserve the historical behavior.
CHINA_SOURCE_CHOICES: tuple[str, ...] = (
    "china",
    "china-aliyun",
    "china-ustc",
    "china-tencent",
    "official",
)

SOURCE_PROFILES: dict[str, SourceProfile] = {
    "auto": SourceProfile(
        name="auto",
        label="auto (→ official)",
        # auto currently resolves to official; connectivity probing is out of
        # scope (see plan §86).
    ),
    "official": SourceProfile(
        name="official",
        label="Official (PyPI + pytorch.org)",
    ),
    "china": SourceProfile(
        name="china",
        label="China: TUNA PyPI + Aliyun PyTorch",
        pypi_index="https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple",
        # Aliyun PyTorch mirror is a flat HTML listing, not a PEP 503
        # registry, so it must be passed via --find-links, not --index-url.
        pytorch_find_links=_PYTORCH_ALIYUN,
    ),
    "china-aliyun": SourceProfile(
        name="china-aliyun",
        label="China: Aliyun PyPI + Aliyun PyTorch",
        pypi_index="https://mirrors.aliyun.com/pypi/simple/",
        pytorch_find_links=_PYTORCH_ALIYUN,
    ),
    "china-ustc": SourceProfile(
        name="china-ustc",
        label="China: USTC PyPI + Aliyun PyTorch",
        pypi_index="https://mirrors.ustc.edu.cn/pypi/simple/",
        pytorch_find_links=_PYTORCH_ALIYUN,
    ),
    "china-tencent": SourceProfile(
        name="china-tencent",
        label="China: Tencent Cloud PyPI + Aliyun PyTorch",
        pypi_index="https://mirrors.cloud.tencent.com/pypi/simple/",
        pytorch_find_links=_PYTORCH_ALIYUN,
    ),
    "offline": SourceProfile(
        name="offline",
        label="Offline (uv/pip cache only, no network)",
        offline=True,
        env={"UV_NO_CONFIG": "1", "UV_OFFLINE": "1"},
    ),
    "custom": SourceProfile(
        name="custom",
        label="Custom (user-provided env vars)",
        # No index overrides here: the user's UV_INDEX_URL / UV_FIND_LINKS /
        # UV_EXTRA_INDEX_URL are inherited from the process environment.
    ),
}


def resolve_source(name: str) -> SourceProfile:
    """Resolve a source profile name to its :class:`SourceProfile`.

    ``"auto"`` currently resolves to ``"official"``.

    Args:
        name: Source profile name.

    Returns:
        The resolved :class:`SourceProfile`.

    Raises:
        ValueError: If the profile name is unknown.
    """
    if name == "auto":
        name = "official"
    if name not in SOURCE_PROFILES:
        raise ValueError(
            f"Unknown source profile '{name}'. "
            f"Choose from: {', '.join(SOURCE_PROFILES)}"
        )
    return SOURCE_PROFILES[name]


# ---------------------------------------------------------------------------
# uv pip source argument builders
# ---------------------------------------------------------------------------


def build_package_source_args(profile: SourceProfile) -> list[str]:
    """Return ``uv pip install`` source args for ordinary PyPI packages.

    For ``china`` this adds ``--index-url <tuna>`` so every ordinary package
    (fairchem-core, mace-torch, deepmd-kit, tensorflow, …) actually uses the
    China PyPI mirror, not just torch.
    """
    args: list[str] = []
    if profile.name == "custom":
        # custom inherits the user's UV_INDEX_URL / UV_EXTRA_INDEX_URL.
        return args
    if profile.pypi_index:
        args += ["--index-url", profile.pypi_index]
    if profile.pypi_extra_index:
        args += ["--extra-index-url", profile.pypi_extra_index]
    return args


def build_torch_source_args(profile: SourceProfile, cuda_tag: str) -> list[str]:
    """Return ``uv pip install`` source args for a PyTorch wheel.

    ``cuda_tag`` is the wheel channel name (``cpu``, ``cu126``, ``cu128`` …).
    For China profiles this uses ``--find-links`` against the Aliyun flat
    mirror; for ``official`` it uses ``--index-url`` against
    download.pytorch.org. Offline profiles return no source args
    (``--offline`` handles everything).
    """
    if profile.offline or profile.name == "custom":
        # offline: --offline handles everything.  custom: inherit the user's
        # UV_INDEX_URL / UV_FIND_LINKS from the environment, don't override.
        return []
    if profile.pytorch_find_links:
        # The flat wheel page supplies torch itself; its transitive packages
        # must still use the PyPI mirror selected by the user instead of
        # silently falling back to the default index.
        return [
            *build_package_source_args(profile),
            "--find-links",
            profile.pytorch_find_links.format(cuda_tag=cuda_tag),
        ]
    if profile.pytorch_index:
        # Selected probe mirrors keep the ``{cuda_tag}`` template so the same
        # profile serves every CUDA channel.
        return ["--index-url", profile.pytorch_index.format(cuda_tag=cuda_tag)]
    # official default
    return ["--index-url", _PYTORCH_OFFICIAL.format(cuda_tag=cuda_tag)]


def build_offline_args(profile: SourceProfile) -> list[str]:
    """Return ``uv pip install`` offline flags for an offline profile."""
    if profile.offline:
        return ["--offline"]
    return []


# ---------------------------------------------------------------------------
# Mainland mirror candidates (§2.9) and probing (§5.11)
# ---------------------------------------------------------------------------

#: Probe timeouts from the spec.
CHECK_TIMEOUT_S = 5.0
MEASURE_TIME_LIMIT_S = 2.0
MEASURE_MAX_BYTES = 20 * 1024 * 1024
PROBE_TOTAL_BUDGET_S = 40.0

#: Measured when the plan pins nothing on PyPI (NEP alone: Calorine comes from
#: a git commit). Its remaining dependencies still need an index, so "no pins"
#: must not mean "no mirror". ASE has a short file list; the one of numpy is
#: 2.5 MB and can use up the time limit of the check.
PROBE_PIN_WITHOUT_PINS = "ase==3.26.0"


@dataclass(frozen=True)
class MirrorCandidate:
    """One candidate package index / wheel listing.

    ``url`` is the index root for ``kind == "index"`` (with ``{cuda_tag}`` for
    PyTorch candidates), or the flat wheel listing for ``kind == "flat"``.
    """

    name: str
    label: str
    channel: str  # "pypi" or "pytorch"
    url: str
    kind: str = "index"
    served_from_note: str = ""


#: PyPI candidates kept as data. Order is stable and puts primary self-hosted
#: mirrors before mirrors that redirect to another one, so de-duplication by
#: final file host keeps the primary.
PYPI_MIRROR_CANDIDATES: tuple[MirrorCandidate, ...] = (
    MirrorCandidate("official", "Official (PyPI)", "pypi", "https://pypi.org/simple"),
    MirrorCandidate(
        "tuna",
        "TUNA",
        "pypi",
        "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple",
    ),
    MirrorCandidate(
        "bfsu", "BFSU", "pypi", "https://mirrors.bfsu.edu.cn/pypi/web/simple"
    ),
    MirrorCandidate(
        "aliyun", "Aliyun", "pypi", "https://mirrors.aliyun.com/pypi/simple/"
    ),
    MirrorCandidate(
        "tencent",
        "Tencent Cloud",
        "pypi",
        "https://mirrors.cloud.tencent.com/pypi/simple/",
    ),
    MirrorCandidate(
        "huawei",
        "Huawei Cloud",
        "pypi",
        "https://mirrors.huaweicloud.com/repository/pypi/simple",
    ),
    MirrorCandidate("nju", "NJU", "pypi", "https://mirror.nju.edu.cn/pypi/web/simple"),
    MirrorCandidate("pku", "PKU", "pypi", "https://mirrors.pku.edu.cn/pypi/web/simple"),
    MirrorCandidate("zju", "ZJU", "pypi", "https://mirrors.zju.edu.cn/pypi/web/simple"),
    MirrorCandidate(
        "sustech",
        "SUSTech",
        "pypi",
        "https://mirrors.sustech.edu.cn/pypi/web/simple",
    ),
    MirrorCandidate(
        "nyist", "NYIST", "pypi", "https://mirror.nyist.edu.cn/pypi/web/simple"
    ),
    MirrorCandidate(
        "ustc",
        "USTC",
        "pypi",
        "https://mirrors.ustc.edu.cn/pypi/simple/",
        served_from_note="files served by TUNA",
    ),
    MirrorCandidate(
        "cernet",
        "CERNET",
        "pypi",
        "https://mirrors.cernet.edu.cn/pypi/web/simple",
        served_from_note="files served by TUNA",
    ),
    MirrorCandidate(
        "lzu",
        "LZU",
        "pypi",
        "https://mirror.lzu.edu.cn/pypi/web/simple",
        served_from_note="files served by TUNA; one release behind",
    ),
    MirrorCandidate(
        "jlu",
        "JLU",
        "pypi",
        "https://mirrors.jlu.edu.cn/pypi/web/simple",
        served_from_note="files served by BFSU",
    ),
    MirrorCandidate(
        "hit",
        "HIT",
        "pypi",
        "https://mirrors.hit.edu.cn/pypi/web/simple",
        served_from_note="files served by BFSU",
    ),
    MirrorCandidate(
        "njtech",
        "NJTech",
        "pypi",
        "https://mirrors.njtech.edu.cn/pypi/web/simple",
        served_from_note="files served by NJU",
    ),
    MirrorCandidate(
        "douban",
        "Douban",
        "pypi",
        "https://pypi.doubanio.com/simple",
        served_from_note="files served by Tencent",
    ),
    MirrorCandidate(
        "sjtu",
        "SJTU",
        "pypi",
        "https://mirror.sjtu.edu.cn/pypi/web/simple",
        served_from_note="files served from files.pythonhosted.org (abroad)",
    ),
    MirrorCandidate(
        "hust",
        "HUST",
        "pypi",
        "https://mirrors.hust.edu.cn/pypi/web/simple",
        served_from_note="missing newest releases",
    ),
    MirrorCandidate(
        "volces",
        "Volcengine",
        "pypi",
        "https://mirrors.volces.com/pypi/simple",
        served_from_note="missing newest releases",
    ),
)

#: PyTorch wheel candidates. ``official`` stays in the list; Aliyun is a flat
#: HTML page (``--find-links``), the others are index-type mirrors.
PYTORCH_MIRROR_CANDIDATES: tuple[MirrorCandidate, ...] = (
    MirrorCandidate(
        "official",
        "Official (pytorch.org)",
        "pytorch",
        "https://download.pytorch.org/whl/{cuda_tag}",
    ),
    MirrorCandidate(
        "aliyun",
        "Aliyun PyTorch",
        "pytorch",
        "https://mirrors.aliyun.com/pytorch-wheels/{cuda_tag}/",
        kind="flat",
    ),
    MirrorCandidate(
        "sjtu",
        "SJTU PyTorch",
        "pytorch",
        "https://mirror.sjtu.edu.cn/pytorch-wheels/{cuda_tag}",
    ),
    MirrorCandidate(
        "nju",
        "NJU PyTorch",
        "pytorch",
        "https://mirrors.nju.edu.cn/pytorch/whl/{cuda_tag}",
    ),
)

#: Host names that serve China mirrors' own files. A different final host that
#: is neither one of these nor a ``.cn`` host is reported as abroad.
_CHINA_FILE_HOSTS = frozenset(
    {
        "mirrors.tuna.tsinghua.edu.cn",
        "mirrors.bfsu.edu.cn",
        "mirrors.aliyun.com",
        "mirrors.cloud.tencent.com",
        "mirrors.huaweicloud.com",
        "repo.huaweicloud.com",
        "mirror.nju.edu.cn",
        "mirrors.pku.edu.cn",
        "mirrors.zju.edu.cn",
        "mirrors.sustech.edu.cn",
        "mirror.nyist.edu.cn",
        "mirrors.ustc.edu.cn",
        "mirrors.cernet.edu.cn",
        "mirror.lzu.edu.cn",
        "mirrors.jlu.edu.cn",
        "mirrors.hit.edu.cn",
        "mirrors.njtech.edu.cn",
        "pypi.doubanio.com",
        "mirror.sjtu.edu.cn",
        "ftp.sjtu.edu.cn",
        "mirrors.hust.edu.cn",
        "mirrors.volces.com",
    }
)


@dataclass
class ProbeResult:
    """One probed mirror candidate."""

    channel: str
    name: str
    label: str
    url_template: str
    kind: str = "index"
    listing_url: str = ""
    index_url: str = ""
    file_host: str = ""
    speed_bps: float | None = None
    listing_seconds: float | None = None
    estimated_seconds: float | None = None
    note: str = ""
    usable: bool = False
    rank: int | None = None
    wheel_url: str = ""
    wheel_bytes: int | None = None

    @property
    def display_label(self) -> str:
        return self.label


_PIN_RE = re.compile(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?==([^;\s]+)")
_HREF_RE = re.compile(r"""href\s*=\s*["']([^"']+)["']""", re.IGNORECASE)


def _parse_pin(requirement: str) -> tuple[str, str] | None:
    match = _PIN_RE.match(requirement.strip())
    if not match:
        return None
    return canonicalize_name(match.group(1)), match.group(2)


def _fetch_text(url: str, timeout: float) -> tuple[str, str]:
    """Fetch a text listing; returns ``(text, final_url)``."""
    request = urllib.request.Request(  # noqa: S310 - fixed https/file mirrors
        url, headers={"User-Agent": "mliport-installer/1"}
    )
    with urllib.request.urlopen(request, timeout=max(0.2, timeout)) as response:  # noqa: S310
        raw = response.read()
        return raw.decode("utf-8", errors="replace"), response.geturl()


def _links_from_listing(base_url: str, text: str) -> list[tuple[str, str]]:
    """Return ``(absolute_url, filename)`` for every href in a listing."""
    links: list[tuple[str, str]] = []
    for href in _HREF_RE.findall(text):
        absolute = urljoin(base_url, html.unescape(href))
        filename = unquote(absolute.split("#", 1)[0].rstrip("/").split("/")[-1])
        if filename:
            links.append((absolute, filename))
    return links


def _filename_matches(filename: str, dist: str, version: str) -> bool:
    low = filename.lower()
    version_low = version.lower()
    for dist_form in (dist.replace("-", "_"), dist.replace("-", ".")):
        prefix = dist_form.lower() + "-"
        if not low.startswith(prefix):
            continue
        rest = low[len(prefix) :]
        if rest.startswith(version_low):
            boundary = rest[len(version_low) : len(version_low) + 1]
            if boundary in ("", "-", ".", "_"):
                return True
    return False


def _wheel_score(filename: str) -> int:
    low = filename.lower()
    score = 0
    if low.endswith(".whl"):
        score += 100
    if "manylinux" in low or "linux" in low:
        score += 40
    if "x86_64" in low:
        score += 20
    if "cp312" in low:
        score += 10
    elif "cp311" in low or "cp313" in low or "cp310" in low or "py3" in low:
        score += 5
    return score


def _best_file(
    links: Sequence[tuple[str, str]], dist: str, version: str
) -> tuple[str, str] | None:
    matches = [
        (url, filename)
        for url, filename in links
        if _filename_matches(filename, dist, version)
    ]
    if not matches:
        return None
    # Prefer wheels, Linux x86_64 wheels, and the current Python tags.
    matches.sort(key=lambda item: _wheel_score(item[1]), reverse=True)
    return matches[0]


def _is_china_host(host: str) -> bool:
    hostname = host.split(":", 1)[0]
    return hostname.endswith(".cn") or hostname in _CHINA_FILE_HOSTS


def _small_range_final_host(url: str, timeout: float) -> tuple[str, str, int | None]:
    """Range request that shows the final file host and file size."""
    request = urllib.request.Request(  # noqa: S310
        url,
        headers={"Range": "bytes=0-1023", "User-Agent": "mliport-installer/1"},
    )
    with urllib.request.urlopen(request, timeout=max(0.2, timeout)) as response:  # noqa: S310
        final_url = response.geturl()
        response.read(1024)
        total = None
        content_range = response.headers.get("Content-Range", "")
        if "/" in content_range:
            tail = content_range.rsplit("/", 1)[-1].strip()
            if tail.isdigit():
                total = int(tail)
        elif response.headers.get("Content-Length", "").isdigit():
            total = int(response.headers["Content-Length"])
        parsed = urlsplit(final_url)
        host = parsed.netloc or parsed.hostname or ""
        return final_url, host, total


def _measure_download(url: str, time_limit: float, max_bytes: int) -> dict:
    """Stream a range download in a worker thread with a hard time cap."""
    state: dict = {"bytes": 0, "total": None, "error": None, "status": None}
    stop = Event()

    def worker() -> None:
        try:
            request = urllib.request.Request(  # noqa: S310
                url,
                headers={
                    "Range": f"bytes=0-{max_bytes - 1}",
                    "User-Agent": "mliport-installer/1",
                },
            )
            with urllib.request.urlopen(request, timeout=max(0.2, time_limit)) as resp:  # noqa: S310
                state["status"] = getattr(resp, "status", None)
                content_range = resp.headers.get("Content-Range", "")
                if "/" in content_range:
                    tail = content_range.rsplit("/", 1)[-1].strip()
                    if tail.isdigit():
                        state["total"] = int(tail)
                elif resp.headers.get("Content-Length", "").isdigit():
                    state["total"] = int(resp.headers["Content-Length"])
                while not stop.is_set() and state["bytes"] < max_bytes:
                    chunk = resp.read(min(256 * 1024, max_bytes - state["bytes"]))
                    if not chunk:
                        break
                    state["bytes"] += len(chunk)
        except Exception as exc:  # noqa: BLE001 - probe records the failure
            state["error"] = f"{type(exc).__name__}: {exc}"

    thread = Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=max(0.05, time_limit))
    stop.set()
    return state


def _check_pypi_candidate(
    candidate: MirrorCandidate, pins: Sequence[tuple[str, str]], timeout: float
) -> ProbeResult:
    row = ProbeResult(
        channel="pypi",
        name=candidate.name,
        label=candidate.label,
        url_template=candidate.url,
        kind="index",
        index_url=candidate.url,
    )
    if not pins:
        row.note = "no pinned PyPI packages in plan"
        return row
    deadline = time.monotonic() + timeout
    chosen: tuple[str, str, str, str] | None = None
    for dist, version in pins:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            row.note = "check timeout"
            return row
        package_url = candidate.url.rstrip("/") + "/" + quote(dist) + "/"
        try:
            text, final_listing = _fetch_text(package_url, remaining)
        except Exception as exc:  # noqa: BLE001
            row.note = f"index failed for {dist}: {type(exc).__name__}"
            return row
        best = _best_file(_links_from_listing(final_listing, text), dist, version)
        if best is None:
            row.note = f"missing pinned {dist}=={version}"
            return row
        if chosen is None or _wheel_score(best[1]) > _wheel_score(chosen[3]):
            chosen = (dist, version, best[0], best[1])
    assert chosen is not None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        row.note = "check timeout"
        return row
    try:
        _final_url, host, total = _small_range_final_host(chosen[2], remaining)
    except Exception as exc:  # noqa: BLE001
        row.note = f"file host check failed: {type(exc).__name__}"
        return row
    row.file_host = host
    row.wheel_url = chosen[2]
    row.wheel_bytes = total
    row.listing_url = candidate.url.rstrip("/") + "/" + quote(chosen[0]) + "/"
    notes = []
    if candidate.served_from_note:
        notes.append(candidate.served_from_note)
    if candidate.name != "official" and host and not _is_china_host(host):
        notes.append("files served from abroad")
    if candidate.name == "official":
        notes.append("official source")
    row.note = "; ".join(dict.fromkeys(notes))
    row.usable = True
    return row


def _check_pytorch_candidate(
    candidate: MirrorCandidate, pins: Sequence[tuple[str, str]], timeout: float
) -> ProbeResult:
    row = ProbeResult(
        channel="pytorch",
        name=candidate.name,
        label=candidate.label,
        url_template=candidate.url,
        kind=candidate.kind,
    )
    if not pins:
        row.note = "no pinned PyTorch wheels in plan"
        return row
    deadline = time.monotonic() + timeout
    chosen: tuple[str, str, str, str, str] | None = None
    for dist, version in pins:
        tag = version.split("+", 1)[1] if "+" in version else "cpu"
        rendered = candidate.url.format(cuda_tag=tag)
        if candidate.kind == "flat":
            listing_url = rendered
        else:
            listing_url = rendered.rstrip("/") + f"/{quote(dist)}/"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            row.note = "check timeout"
            return row
        try:
            text, final_listing = _fetch_text(listing_url, remaining)
        except Exception as exc:  # noqa: BLE001
            row.note = f"index failed for {dist}: {type(exc).__name__}"
            return row
        best = _best_file(_links_from_listing(final_listing, text), dist, version)
        if best is None:
            row.note = f"missing pinned {dist}=={version}"
            return row
        if chosen is None or _wheel_score(best[1]) > _wheel_score(chosen[3]):
            chosen = (dist, version, best[0], best[1], listing_url)
    assert chosen is not None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        row.note = "check timeout"
        return row
    try:
        _final_url, host, total = _small_range_final_host(chosen[2], remaining)
    except Exception as exc:  # noqa: BLE001
        row.note = f"file host check failed: {type(exc).__name__}"
        return row
    row.file_host = host
    row.wheel_url = chosen[2]
    row.wheel_bytes = total
    row.listing_url = chosen[4]
    row.index_url = candidate.url
    notes = []
    if candidate.served_from_note:
        notes.append(candidate.served_from_note)
    if candidate.name != "official" and host and not _is_china_host(host):
        notes.append("files served from abroad")
    if candidate.name == "official":
        notes.append("official source")
    row.note = "; ".join(dict.fromkeys(notes))
    row.usable = True
    return row


def _dedupe_by_file_host(rows: list[ProbeResult]) -> list[ProbeResult]:
    kept: list[ProbeResult] = []
    seen_hosts: dict[str, str] = {}
    for row in rows:
        if not row.usable:
            kept.append(row)
            continue
        host = row.file_host
        if host and host in seen_hosts:
            row.usable = False
            extra = f"same file host as {seen_hosts[host]}"
            row.note = f"{row.note}; {extra}" if row.note else extra
            kept.append(row)
            continue
        if host:
            seen_hosts[host] = row.name
        kept.append(row)
    return kept


def _measure_row(row: ProbeResult, time_limit: float, max_bytes: int) -> None:
    if not row.usable:
        return
    if not row.wheel_url:
        row.usable = False
        row.note = "no wheel URL to measure"
        return
    # Time fetching the listing serially (same conditions for every mirror).
    try:
        started = time.monotonic()
        _fetch_text(row.listing_url, max(0.2, time_limit))
        row.listing_seconds = time.monotonic() - started
    except Exception as exc:  # noqa: BLE001
        row.usable = False
        row.note = f"listing fetch failed: {type(exc).__name__}"
        return
    started = time.monotonic()
    state = _measure_download(row.wheel_url, time_limit, max_bytes)
    elapsed = max(time.monotonic() - started, 1e-6)
    if state["error"] and not state["bytes"]:
        row.usable = False
        row.note = f"download failed: {state['error']}"
        return
    downloaded = int(state["bytes"])
    if downloaded <= 0:
        row.usable = False
        row.note = "download measurement got no data"
        return
    row.speed_bps = downloaded / elapsed
    if state.get("total"):
        row.wheel_bytes = int(state["total"])
    planned_bytes = row.wheel_bytes or downloaded
    row.estimated_seconds = (row.listing_seconds or 0.0) + planned_bytes / row.speed_bps
    row.usable = True


def probe_sources(
    pypi_pins: Sequence[str],
    torch_pins: Sequence[str] = (),
    *,
    cuda_tag: str = "cpu",
    pypi_candidates: Sequence[MirrorCandidate] | None = None,
    pytorch_candidates: Sequence[MirrorCandidate] | None = None,
    check_timeout: float = CHECK_TIMEOUT_S,
    measure_time_limit: float = MEASURE_TIME_LIMIT_S,
    measure_max_bytes: int = MEASURE_MAX_BYTES,
    total_budget: float = PROBE_TOTAL_BUDGET_S,
) -> dict[str, list[ProbeResult]]:
    """Check and measure mainland mirrors for the plan's pinned wheels.

    Returns a dict with ``"pypi"`` and ``"pytorch"`` result lists. Each list
    contains usable rows first (ranked 1..n by estimated total time), then
    unusable rows with the reason in ``note``.
    """
    pypi_candidates = (
        PYPI_MIRROR_CANDIDATES if pypi_candidates is None else pypi_candidates
    )
    pytorch_candidates = (
        PYTORCH_MIRROR_CANDIDATES if pytorch_candidates is None else pytorch_candidates
    )
    parsed_pypi = [
        item
        for pin in (pypi_pins or (PROBE_PIN_WITHOUT_PINS,))
        if (item := _parse_pin(pin))
    ]
    parsed_torch = []
    for pin in torch_pins:
        item = _parse_pin(pin)
        if item is not None:
            parsed_torch.append(item)

    start = time.monotonic()
    results: dict[str, list[ProbeResult]] = {"pypi": [], "pytorch": []}

    def check_all(
        candidates: Sequence[MirrorCandidate],
        pins: Sequence[tuple[str, str]],
        checker,
    ) -> list[ProbeResult]:
        if not candidates:
            return []
        workers = min(16, max(1, len(candidates)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(checker, candidate, pins, check_timeout)
                for candidate in candidates
            ]
            return [future.result() for future in futures]

    pypi_rows = check_all(pypi_candidates, parsed_pypi, _check_pypi_candidate)
    torch_rows = check_all(pytorch_candidates, parsed_torch, _check_pytorch_candidate)
    pypi_rows = _dedupe_by_file_host(pypi_rows)
    torch_rows = _dedupe_by_file_host(torch_rows)

    # Measure one at a time so mirrors do not compete for bandwidth.
    for rows in (pypi_rows, torch_rows):
        for row in rows:
            if not row.usable:
                continue
            remaining = total_budget - (time.monotonic() - start)
            if remaining <= 0.2:
                row.usable = False
                row.note = "probe time budget exhausted"
                continue
            _measure_row(row, min(measure_time_limit, remaining), measure_max_bytes)

    for channel, rows in (("pypi", pypi_rows), ("pytorch", torch_rows)):
        usable = [row for row in rows if row.usable]
        usable.sort(
            key=lambda row: (
                row.estimated_seconds if row.estimated_seconds is not None else 1e18,
                row.name,
            )
        )
        for rank, row in enumerate(usable, start=1):
            row.rank = rank
        results[channel] = usable + [row for row in rows if not row.usable]
    return results


def format_probe_table(
    results: Mapping[str, Sequence[ProbeResult]],
) -> str:
    """Human-readable benchmark table (mirror, host, speed, est, note)."""
    header = (
        f"{'Channel':<8} {'#':>2}  {'Mirror':<24} {'File host':<28} "
        f"{'Speed':>10} {'Est. time':>9}  Note"
    )
    lines = [header, "-" * len(header)]
    for channel in ("pypi", "pytorch"):
        for row in results.get(channel, ()):
            rank = str(row.rank) if row.rank is not None else "-"
            speed = (
                f"{row.speed_bps / 1e6:.2f} MB/s" if row.speed_bps is not None else "-"
            )
            est = (
                f"{row.estimated_seconds:.1f} s"
                if row.estimated_seconds is not None
                else "-"
            )
            lines.append(
                f"{channel:<8} {rank:>2}  {row.label[:24]:<24} "
                f"{(row.file_host or '-')[:28]:<28} {speed:>10} {est:>9}  "
                f"{row.note}"
            )
    return "\n".join(lines)


def fastest_result(rows: Sequence[ProbeResult]) -> ProbeResult | None:
    return next((row for row in rows if row.usable and row.rank is not None), None)


def profile_from_probe(
    pypi_row: ProbeResult | None,
    pytorch_row: ProbeResult | None,
) -> SourceProfile:
    """Build the effective SourceProfile from chosen PyPI/PyTorch mirrors."""
    pypi_index = pypi_row.url_template if pypi_row is not None else None
    pytorch_index = None
    pytorch_find_links = None
    if pytorch_row is not None:
        if pytorch_row.kind == "flat":
            pytorch_find_links = pytorch_row.url_template
        else:
            pytorch_index = pytorch_row.url_template
    pypi_label = pypi_row.label if pypi_row is not None else "default"
    torch_label = pytorch_row.label if pytorch_row is not None else "default"
    return SourceProfile(
        name="china",
        label=f"China: {pypi_label} PyPI + {torch_label} PyTorch",
        pypi_index=pypi_index,
        pytorch_index=pytorch_index,
        pytorch_find_links=pytorch_find_links,
    )

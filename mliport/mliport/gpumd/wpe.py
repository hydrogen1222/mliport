"""Wisevolve Potential Engine (WPE) as the force engine of native GPUMD.

WPE is a closed-source library (``libwisevolve_potential.so``) that replaces
GPUMD's own NEP evaluation. It is linked into a separate executable,
``gpumd-wpe``; the ``run.in`` language and the output files are GPUMD's.

The checks here run before a GPU is used, because WPE stops with a bare status
number when it is given a model it cannot evaluate.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mliport.model_record import hash_model_path
from mliport.nep_model_format import read_nep_model_metadata

if TYPE_CHECKING:
    from collections.abc import Mapping

WPE_LIBRARY = "libwisevolve_potential.so"

#: Newest GPUMD commit that mliport has run on a V100 and that WPE 1.0.0 builds
#: against. GPUMD's copy of the WPE header was reformatted on 2026-11-19
#: (6e932536), which the build rejects, and its force interface changed on
#: 2026-12-08 (9e93094b), which the WPE adapter does not compile against.
WPE_GPUMD_COMMIT = "aa63ffdd60dc57c03b5641a9b29eb329514452c9"

_MAX_HIDDEN_NEURONS = 256
_BANNER = re.compile(r"^Potential engine:\s*(.+?)\s+(\S+)\s*$", re.MULTILINE)


def links_wpe(path: str | Path) -> bool | None:
    """Whether an executable is linked with WPE; ``None`` for a wrapper script."""
    with Path(path).open("rb") as handle:
        if handle.read(4) != b"\x7fELF":
            return None
        handle.seek(0)
        content = handle.read()
    return WPE_LIBRARY.encode("ascii") in content


def require_matching_build(path: str | Path, runtime: str) -> None:
    """Refuse ``gpumd`` under the name of WPE and the other way round."""
    linked = links_wpe(path)
    if runtime == "wpe" and linked is False:
        raise ValueError(
            f"NEP_RUNTIME=wpe needs a GPUMD built with WPE, but {path} is not "
            f"linked with {WPE_LIBRARY}. Build one with "
            "./scripts/build_gpumd.sh --wpe DIR --wpe-lib DIR."
        )
    if runtime == "gpumd" and linked:
        raise ValueError(
            f"{path} is a GPUMD built with WPE. Set NEP_RUNTIME=wpe, so that the "
            "run is recorded with the engine that computes it."
        )


def require_supported_model(path: str | Path) -> None:
    """Refuse a NEP file that WPE 1.0.0 cannot evaluate."""
    model = Path(path)
    data = read_nep_model_metadata(model)
    if data["format_version"] is not None:
        target = model.with_name(f"{model.stem}-nep4{model.suffix or '.txt'}")
        raise ValueError(
            f"WPE 1.0.0 reads legacy nep4 files; {model.name} has format_version "
            f"{data['format_version']}. Export it with GPUMD's converter: "
            "python potentials/nep/nep_model_converter.py --reverse "
            f"{model} {target}"
        )
    if data["legacy_model_version"] != 4:
        raise ValueError(
            f"WPE supports NEP4 and NEP4-ZBL; {model.name} is "
            f"{data['model_token']!r}."
        )
    l_max = data["l_max"]
    if l_max and l_max[0] != 4:
        raise ValueError(
            f"WPE needs a three-body l_max of 4; {model.name} has {l_max[0]}."
        )
    neurons = data["hidden_neurons"]
    if neurons is not None and neurons > _MAX_HIDDEN_NEURONS:
        raise ValueError(
            f"WPE supports at most {_MAX_HIDDEN_NEURONS} hidden neurons; "
            f"{model.name} has {neurons}."
        )


def library_identity(
    executable: str | Path, env: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Path and SHA-256 of the WPE library that ``executable`` will load."""
    record: dict[str, Any] = {"path": None, "sha256": None, "error": None}
    try:
        listing = subprocess.run(  # noqa: S603 - fixed argv, shell=False
            ["ldd", str(executable)],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
            env=None if env is None else dict(env),
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record
    line = next((ln for ln in listing.splitlines() if WPE_LIBRARY in ln), None)
    if line is None:
        record["error"] = "ldd does not list the WPE library"
    elif "not found" in line:
        raise ValueError(
            f"{executable} cannot find {WPE_LIBRARY}. The library was moved after "
            "the build; build again or add its directory to LD_LIBRARY_PATH."
        )
    else:
        library = Path(line.split("=>", 1)[-1].split("(", 1)[0].strip()).resolve()
        record["path"] = str(library)
        record["sha256"] = hash_model_path(library, error_class=ValueError)
    return record


def reported_engine(stdout: str) -> dict[str, str] | None:
    """Engine name and version that GPUMD printed, if it used WPE."""
    match = _BANNER.search(stdout)
    if match is None:
        return None
    return {"name": match.group(1), "version": match.group(2)}


__all__ = [
    "WPE_GPUMD_COMMIT",
    "WPE_LIBRARY",
    "library_identity",
    "links_wpe",
    "reported_engine",
    "require_matching_build",
    "require_supported_model",
]

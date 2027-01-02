"""cuEquivariance acceleration guard for MACE and SevenNet.

cuEquivariance is an optional extra and is not installed by default. When it
is missing or its GPU ops library fails to load, mliport fails closed instead
of letting cuEquivariance silently fall back to its slow generic path.
"""

from __future__ import annotations

import sys
from pathlib import Path

CUEQ_REQUIREMENTS: tuple[str, ...] = (
    "cuequivariance==0.6.1",
    "cuequivariance-torch==0.6.1",
    "cuequivariance-ops-torch-cu12==0.6.1",
)


def cueq_install_hint() -> str:
    constraints = Path(sys.prefix) / "mliport-constraints.txt"
    packages = " ".join(CUEQ_REQUIREMENTS)
    return (
        "ACCELERATOR=cueq needs the optional cuEquivariance packages in this "
        "environment. Install with the environment constraints file:\n"
        f"  uv pip install --python {sys.executable} --constraint "
        f"{constraints} {packages}\n"
        "Python 3.13 has no cuequivariance-ops-torch-cu12 wheel."
    )


def require_cueq(device: str) -> None:
    """Verify cuEquivariance and (on CUDA) its ops library really load."""
    try:
        import cuequivariance  # noqa: F401, PLC0415
        import cuequivariance_torch  # noqa: F401, PLC0415
    except Exception as exc:  # noqa: BLE001 - report any import/load failure
        raise ImportError(f"{cueq_install_hint()}\nUnderlying error: {exc}") from exc
    if str(device).strip().lower() != "cpu":
        try:
            import cuequivariance_ops_torch  # noqa: F401, PLC0415
        except Exception as exc:  # noqa: BLE001 - ops library / CUDA load
            raise RuntimeError(
                "ACCELERATOR=cueq on CUDA requires the cuEquivariance GPU ops "
                "library, but it failed to load; mliport refuses the slow "
                f"generic fallback.\n{cueq_install_hint()}\nUnderlying error: {exc}"
            ) from exc


__all__ = ["CUEQ_REQUIREMENTS", "cueq_install_hint", "require_cueq"]

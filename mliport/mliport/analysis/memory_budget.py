"""Pre-flight memory estimate for trajectory analyses (issue #137).

A very large trajectory used to be loaded until the kernel's OOM killer ended
the process, leaving no result and no message.  The estimate here is computed
from the trajectory's frame/atom counts *before* any coordinates are read; when
it exceeds the memory this process can actually use, the analysis stops with a
message that says how much is needed, how much is available and which
``--stride`` / frame range would fit.

The estimate is deliberately conservative and is only a guard: it never changes
what an analysis computes.  ``MLIPORT_MEMORY_CHECK=off`` disables the refusal
for a machine whose memory the operating system cannot report correctly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

#: Float64 bytes per Cartesian coordinate triple.
_TRIPLE_BYTES = 3 * 8
#: Working memory of one atom block of the FFT estimator (see ``msd.py``).
_FFT_BLOCK_BYTES = 512 * 1024**2
#: Frame blocks of the drift reductions (see ``drift.py``) plus interpreter.
_FIXED_OVERHEAD_BYTES = 1024**3
_GIB = 1024**3
_MAX_SUGGESTED_STRIDE = 256

DISABLE_ENV = "MLIPORT_MEMORY_CHECK"


class MemoryBudgetError(MemoryError):
    """The analysis would not fit in the memory available to this process."""


@dataclass(frozen=True, slots=True)
class MsdMemoryEstimate:
    frames: int
    atoms: int
    mobile_atoms: int
    positions_bytes: int
    displacement_bytes: int
    working_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.positions_bytes + self.displacement_bytes + self.working_bytes


def estimate_msd_memory(
    *,
    frames: int,
    atoms: int,
    mobile_atoms: int,
    wrapped: bool = False,
    method: str = "fft",
) -> MsdMemoryEstimate:
    """Peak resident memory of one native MSD run (bytes, upper-bound style).

    ``positions`` is the stored trajectory, ``displacement`` the mobile-atom
    displacement array the estimator reads, and ``working`` the larger of the
    estimator buffers and, for wrapped input, the temporaries of the periodic
    unwrapping.
    """

    frames = max(int(frames), 0)
    positions = frames * atoms * _TRIPLE_BYTES + frames * 9 * 8
    displacement = frames * mobile_atoms * _TRIPLE_BYTES
    working = _FIXED_OVERHEAD_BYTES
    if method == "direct":
        # One lagged difference and its square, each up to a full window.
        working += 2 * displacement
    else:
        working += _FFT_BLOCK_BYTES
    if wrapped:
        # consecutive steps + minimum-image result + cumulative sum + the
        # continuous trajectory itself are alive together during unwrapping.
        working = max(working, 4 * frames * atoms * _TRIPLE_BYTES)
        displacement = max(displacement, frames * atoms * _TRIPLE_BYTES)
    return MsdMemoryEstimate(
        frames=frames,
        atoms=atoms,
        mobile_atoms=mobile_atoms,
        positions_bytes=positions,
        displacement_bytes=displacement,
        working_bytes=working,
    )


def _read_int(path: str) -> int | None:
    try:
        text = Path(path).read_text(encoding="ascii").strip()
    except (OSError, ValueError):
        return None
    if not text or text == "max":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def available_memory_bytes() -> int | None:
    """Memory this process can still allocate, or ``None`` when unknown.

    The smaller of the kernel's ``MemAvailable`` and any container (cgroup)
    limit minus current usage.  Swap is intentionally not counted: an analysis
    that only fits by swapping is not a run to start silently.
    """

    candidates: list[int] = []
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                candidates.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError, IndexError):
        pass
    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ):
        limit = _read_int(limit_path)
        usage = _read_int(usage_path)
        # Values near 2**63 are "unlimited" in cgroup v1.
        if limit is not None and usage is not None and limit < 2**60:
            candidates.append(max(limit - usage, 0))
    return min(candidates) if candidates else None


def _fmt(nbytes: float) -> str:
    return f"{nbytes / _GIB:.1f} GiB"


def check_msd_memory(
    *,
    frames: int,
    atoms: int,
    mobile_atoms: int,
    wrapped: bool = False,
    method: str = "fft",
    stride: int = 1,
    available_bytes: int | None = None,
) -> MsdMemoryEstimate:
    """Raise :class:`MemoryBudgetError` if the MSD cannot fit; else return the estimate.

    ``frames`` is the number of frames that would be stored (after any
    ``--start-frame/--stop-frame/--stride`` selection).  ``available_bytes``
    overrides the detected memory (tests, or a caller that knows better).
    """

    estimate = estimate_msd_memory(
        frames=frames,
        atoms=atoms,
        mobile_atoms=mobile_atoms,
        wrapped=wrapped,
        method=method,
    )
    if os.environ.get(DISABLE_ENV, "").strip().lower() in {"off", "0", "false", "no"}:
        return estimate
    available = available_memory_bytes() if available_bytes is None else available_bytes
    if available is None or estimate.total_bytes <= available:
        return estimate

    suggestion = ""
    for factor in range(2, _MAX_SUGGESTED_STRIDE + 1):
        reduced = estimate_msd_memory(
            frames=-(-frames // factor),
            atoms=atoms,
            mobile_atoms=mobile_atoms,
            wrapped=wrapped,
            method=method,
        )
        if reduced.total_bytes <= available:
            total_factor = factor * max(int(stride), 1)
            suggestion = (
                f" --stride {total_factor} (keep every {total_factor}-th frame; the "
                f"lag grid becomes {total_factor} times coarser) would need about "
                f"{_fmt(reduced.total_bytes)}."
            )
            break
    raise MemoryBudgetError(
        f"MSD of {frames} frames x {atoms} atoms ({mobile_atoms} mobile) needs "
        f"about {_fmt(estimate.total_bytes)} of RAM (trajectory "
        f"{_fmt(estimate.positions_bytes)}, mobile displacements "
        f"{_fmt(estimate.displacement_bytes)}, working buffers "
        f"{_fmt(estimate.working_bytes)}) but only about {_fmt(available)} is "
        "available. Nothing was read. Use a machine with more memory, or reduce "
        "the trajectory with --stride N and/or --start-frame/--stop-frame."
        f"{suggestion} Set {DISABLE_ENV}=off to skip this check."
    )


__all__ = [
    "DISABLE_ENV",
    "MemoryBudgetError",
    "MsdMemoryEstimate",
    "available_memory_bytes",
    "check_msd_memory",
    "estimate_msd_memory",
]

"""Canonical framework-drift definitions (task book PR-F section 8).

Native MSD and kinisi transport must not silently use different physical
definitions of "the framework drift".  Every backend records both:

* ``drift_mode``       -- ``none``, ``arithmetic_mean`` or ``mass_weighted_com``
  (the reference centre definition);
* ``drift_reference``  -- ``none``, ``nonmobile``, ``all`` or ``indices``
  (which atoms define the drift).

Cross-backend comparisons are only meaningful when both fields agree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mliport.analysis.dataset import TrajectoryDataset

#: Working-memory target (bytes) for one frame block of the drift reduction.
_BLOCK_TARGET_BYTES = 256 * 1024**2

DRIFT_MODES = ("none", "arithmetic_mean", "mass_weighted_com")
DRIFT_REFERENCES = ("none", "nonmobile", "all", "indices")

_CENTER_DEFINITIONS = {
    "none": "no framework drift correction",
    "arithmetic_mean": (
        "unweighted arithmetic mean displacement of the reference atoms"
    ),
    "mass_weighted_com": (
        "mass-weighted center-of-mass displacement of the reference atoms"
    ),
}


def reference_indices(
    dataset: TrajectoryDataset,
    *,
    mobile: np.ndarray,
    drift_reference: str,
    drift_indices: Iterable[int] | None = None,
) -> np.ndarray:
    """Resolve the explicit drift-reference selection (no silent defaults)."""
    mode = str(drift_reference).lower()
    if mode not in DRIFT_REFERENCES:
        raise ValueError(
            f"drift_reference must be one of {DRIFT_REFERENCES}, got {mode!r}"
        )
    if mode == "none":
        if drift_indices is not None:
            raise ValueError("drift_indices is only valid with drift_reference=indices")
        return np.asarray([], dtype=int)
    if mode == "indices":
        if drift_indices is None:
            raise ValueError("drift_reference=indices requires drift_indices")
        reference = dataset.select(indices=drift_indices)
        if np.intersect1d(mobile, reference).size:
            raise ValueError("Drift reference indices overlap the mobile selection")
        return reference
    if mode == "all":
        return np.arange(dataset.natoms, dtype=int)
    reference = np.setdiff1d(np.arange(dataset.natoms), mobile)
    if len(reference) == 0:
        raise ValueError(
            "drift_reference=nonmobile requires at least one framework atom"
        )
    return reference


def drift_displacement(
    continuous_positions_A: np.ndarray,
    *,
    reference: np.ndarray,
    masses: np.ndarray,
    drift_mode: str,
) -> np.ndarray:
    """Per-frame drift displacement for the chosen centre definition."""
    mode = str(drift_mode).lower()
    if mode not in DRIFT_MODES:
        raise ValueError(f"drift_mode must be one of {DRIFT_MODES}, got {mode!r}")
    positions = np.asarray(continuous_positions_A, dtype=float)
    if mode == "none" or len(reference) == 0:
        return np.zeros((positions.shape[0], 3), dtype=float)
    # Each frame's drift depends only on that frame, so frames are processed in
    # blocks: the (frames, reference atoms, 3) displacement array is never
    # materialised for the whole trajectory.
    origin = positions[0, reference]
    weights = np.asarray(masses, dtype=float)[reference]
    block = max(1, _BLOCK_TARGET_BYTES // max(1, len(reference) * 3 * 8 * 3))
    drift = np.empty((positions.shape[0], 3), dtype=float)
    for lo in range(0, positions.shape[0], block):
        displacement = positions[lo : lo + block][:, reference] - origin
        if mode == "arithmetic_mean":
            drift[lo : lo + block] = np.mean(displacement, axis=1)
        else:
            drift[lo : lo + block] = np.average(displacement, axis=1, weights=weights)
    return drift


def drift_semantics(
    *,
    drift_mode: str,
    drift_reference: str,
    reference: np.ndarray,
    symbols: tuple[str, ...] | list[str],
) -> dict[str, object]:
    """Machine-readable drift identity recorded by every backend."""
    mode = str(drift_mode).lower()
    reference_mode = str(drift_reference).lower()
    return {
        "drift_mode": mode,
        "drift_reference": reference_mode,
        "reference_indices": np.asarray(reference, dtype=int),
        "reference_species": sorted({symbols[index] for index in reference}),
        "center_definition": _CENTER_DEFINITIONS[mode],
        "specification": (
            "explicit: drift_mode + drift_reference are recorded per backend; "
            "cross-backend comparison requires both to match"
        ),
    }


def drift_definitions_match(
    left: dict[str, object] | None, right: dict[str, object] | None
) -> bool:
    """True only when two recorded drift definitions are identical."""
    if not left or not right:
        return False
    return str(left.get("drift_mode")) == str(right.get("drift_mode")) and str(
        left.get("drift_reference")
    ) == str(right.get("drift_reference"))


#: Fraction of the mobile-ion mean-squared displacement above which an
#: uncorrected whole-system centre-of-mass motion is reported.
SYSTEM_COM_DRIFT_WARNING_FRACTION = 0.05


def system_com_drift_diagnostics(
    continuous_positions_A: np.ndarray,
    *,
    masses: np.ndarray,
    mobile: np.ndarray,
    drift_reference: str,
) -> dict[str, object]:
    """Quantify whole-system COM motion relative to the mobile-ion MSD.

    A thermostat that does not conserve a zero total momentum (or a run that
    never removed the initial COM momentum) moves every atom together. That
    collective translation is not ion transport, yet without a drift
    correction it adds ``|dR_COM|^2`` to every mobile-ion MSD. The ratio is
    evaluated at the longest time separation of the analysed window.
    """
    positions = np.asarray(continuous_positions_A, dtype=float)
    weights = np.asarray(masses, dtype=float)
    # Every per-frame quantity depends on that frame alone, so frames are
    # reduced in blocks: the weighted copy of all atoms and the mobile
    # displacement array are never materialised for the whole trajectory.
    n_frames = positions.shape[0]
    com = np.empty((n_frames, 3), dtype=float)
    mobile_msd = np.empty(n_frames, dtype=float)
    origin = positions[0, mobile]
    block = max(1, _BLOCK_TARGET_BYTES // max(1, positions.shape[1] * 3 * 8 * 3))
    for lo in range(0, n_frames, block):
        chunk = positions[lo : lo + block]
        com[lo : lo + block] = np.average(chunk, axis=1, weights=weights)
        mobile_disp = chunk[:, mobile] - origin
        mobile_msd[lo : lo + block] = np.mean(np.sum(mobile_disp**2, axis=2), axis=1)
    com_sq = np.sum((com - com[0]) ** 2, axis=1)
    final_mobile = float(mobile_msd[-1])
    final_com = float(com_sq[-1])
    max_com = float(np.sqrt(np.max(com_sq)))
    ratio = final_com / final_mobile if final_mobile > 0 else None
    corrected = str(drift_reference).lower() != "none"
    warning = None
    excessive = ratio is not None and ratio > SYSTEM_COM_DRIFT_WARNING_FRACTION
    if excessive and not corrected:
        warning = (
            "The whole-system centre of mass moved "
            f"{np.sqrt(final_com):.3g} A over the analysed window, which is "
            f"{100.0 * ratio:.1f}% of the uncorrected mobile-ion MSD. That "
            "collective translation is not ion transport. Re-run with "
            "--drift-reference nonmobile (or all), or use an MD COM policy that "
            "removes the centre-of-mass momentum."
        )
    return {
        "system_com_max_displacement_A": max_com,
        "system_com_final_displacement_A": float(np.sqrt(final_com)),
        "mobile_msd_final_A2": final_mobile,
        "system_com_sq_over_mobile_msd": ratio,
        "warning_fraction": SYSTEM_COM_DRIFT_WARNING_FRACTION,
        "drift_corrected": corrected,
        "warning": warning,
    }


def no_framework_drift_notices(
    *,
    drift_reference: str,
    drift_mode: str,
    masses: np.ndarray,
    mobile: np.ndarray,
    collective: bool,
) -> list[str]:
    """Say so when a result is not expressed in the framework frame.

    The collective displacement counts the mobile ions only, so it is the charge
    transport only relative to the framework that carries the opposite charge.
    In a run with zero total momentum the framework recoils against the mobile
    ions, which shrinks that displacement by ``M_framework / M_total`` and the
    conductivity by its square. The tracer diffusivity is barely affected. The
    whole-system centre-of-mass check cannot see this: that centre stays put.
    Subtracting the mean of *all* atoms leaves the same kind of bias, weighted by
    mass or by atom count depending on ``drift_mode``.
    """
    # ``drift_mode=none`` subtracts nothing whatever the reference says.
    uncorrected = "none" in {str(drift_reference).lower(), str(drift_mode).lower()}
    reference = "none" if uncorrected else str(drift_reference).lower()
    masses = np.asarray(masses, dtype=float)
    if len(mobile) >= len(masses) or reference in {"nonmobile", "indices"}:
        return []
    by_count = reference == "all" and str(drift_mode).lower() == "arithmetic_mean"
    weights = np.ones_like(masses) if by_count else masses
    symbol = "N" if by_count else "M"
    total = float(np.sum(weights))
    framework = total - float(np.sum(weights[np.asarray(mobile, dtype=int)]))
    notices = []
    if reference == "none":
        notices.append(
            "No framework-drift correction was applied (--drift-reference none is "
            "the default). For solid electrolytes pass --drift-reference nonmobile."
        )
    if collective:
        ratio = (framework / total) ** 2
        origin = (
            "The mean of all atoms was subtracted, mobile ions included"
            if reference == "all"
            else "With zero total momentum the framework recoils against the mobile "
            "ions"
        )
        notices.append(
            f"Collective quantities are not in the framework frame. {origin}, so "
            f"sigma_collective, D_sigma and D_J come out at ({symbol}_framework/"
            f"{symbol}_total)^2 = {ratio:.3f} of their framework-frame values and "
            f"the Haven ratio {1.0 / ratio:.2f} times too large. Re-run with "
            "--drift-reference nonmobile before using them."
        )
    return notices


__all__ = [
    "DRIFT_MODES",
    "DRIFT_REFERENCES",
    "SYSTEM_COM_DRIFT_WARNING_FRACTION",
    "drift_definitions_match",
    "drift_displacement",
    "drift_semantics",
    "no_framework_drift_notices",
    "reference_indices",
    "system_com_drift_diagnostics",
]

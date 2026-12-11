"""PBC-correct, directional, windowed mean-squared displacement analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase.geometry import find_mic

from mliport.analysis.drift import (
    drift_displacement,
    drift_semantics,
    reference_indices,
    system_com_drift_diagnostics,
)
from mliport.analysis.structure import cell_heights_A
from mliport.analysis.timing import phase
from mliport.analysis.units import (
    diffusion_A2_fs_to_m2_s,
    diffusion_m2_s_to_cm2_s,
)
from mliport.analysis.validation import require_analysis

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import Any

    from mliport.analysis.dataset import TrajectoryDataset
    from mliport.analysis.msd_cache import MsdCoreCache

_VALID_AXES = {"x", "y", "z", "xy", "xz", "yz", "xyz"}
_AXIS_COLUMNS = {"x": 0, "y": 1, "z": 2}


def _normalize_axes(axes: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(axes, str):
        values = tuple(value.strip().lower() for value in axes.split(","))
    else:
        values = tuple(str(value).strip().lower() for value in axes)
    if not values or any(value not in _VALID_AXES for value in values):
        raise ValueError("axes must contain only x, y, z, xy, xz, yz, or xyz")
    if len(set(values)) != len(values):
        raise ValueError("axes contains duplicate selections")
    return values


#: Working-memory target (bytes) for one frame block of a blocked reduction.
_BLOCK_TARGET_BYTES = 256 * 1024**2


def _frames_per_block(natoms: int) -> int:
    return max(1, _BLOCK_TARGET_BYTES // max(1, int(natoms) * 3 * 8 * 4))


def _blocked_step_maxima(
    positions: np.ndarray, inverse_cell: np.ndarray
) -> tuple[float, float]:
    """Largest Cartesian step norm and fractional step component.

    Equivalent to reducing over ``np.diff(positions, axis=0)`` but never holds
    more than one frame block of steps in memory (a maximum is order
    independent, so the blocking does not change the value).
    """

    n_frames = len(positions)
    if n_frames < 2:
        return 0.0, 0.0
    block = _frames_per_block(positions.shape[1])
    maximum_cartesian = 0.0
    maximum_fractional = 0.0
    for lo in range(0, n_frames - 1, block):
        hi = min(lo + block, n_frames - 1)
        steps = positions[lo + 1 : hi + 1] - positions[lo:hi]
        if steps.size == 0:
            continue
        maximum_cartesian = max(
            maximum_cartesian, float(np.max(np.linalg.norm(steps, axis=-1)))
        )
        maximum_fractional = max(
            maximum_fractional, float(np.max(np.abs(steps @ inverse_cell)))
        )
    return maximum_cartesian, maximum_fractional


def unwrap_positions(dataset: TrajectoryDataset) -> tuple[np.ndarray, dict[str, Any]]:
    """Return continuous Cartesian positions and an ambiguity diagnostic."""

    require_analysis(dataset, "msd")
    cell = dataset.cells[0]
    inverse = np.linalg.inv(cell)
    minimum_height = float(np.min(cell_heights_A(cell)))
    if dataset.positions_convention == "wrapped":
        raw_steps = np.diff(dataset.positions, axis=0)
        flat_steps = raw_steps.reshape(-1, 3)
        mic_steps, _ = find_mic(flat_steps, cell, pbc=dataset.pbc)
        cartesian_steps = np.asarray(mic_steps, dtype=float).reshape(raw_steps.shape)
        continuous = np.empty_like(dataset.positions, dtype=float)
        continuous[0] = dataset.positions[0]
        continuous[1:] = dataset.positions[0] + np.cumsum(cartesian_steps, axis=0)
        step_fractional = cartesian_steps @ inverse
        reconstruction = "consecutive ASE general minimum-image"
        exact_images_available = False
    elif dataset.positions_convention == "unwrapped":
        # Exact unwrapped coordinates are already continuous: return a
        # read-only view instead of a trajectory-sized copy (an accidental
        # in-place write raises instead of corrupting the dataset), and take
        # the step maxima block by block instead of materialising every step.
        continuous = dataset.positions.view()
        continuous.flags.writeable = False
        reconstruction = "source unwrapped Cartesian coordinates"
        exact_images_available = True
    else:  # protected by validation, retained for a precise direct-call error
        raise ValueError("Position convention must be wrapped or unwrapped")
    if exact_images_available:
        maximum_cartesian, maximum_fractional = _blocked_step_maxima(
            dataset.positions, inverse
        )
    else:
        cartesian_norms = np.linalg.norm(cartesian_steps, axis=-1)
        maximum_cartesian = (
            float(np.max(cartesian_norms)) if cartesian_norms.size else 0.0
        )
        maximum_fractional = (
            float(np.max(np.abs(step_fractional))) if step_fractional.size else 0.0
        )
    ratio = maximum_cartesian / (0.5 * minimum_height)
    if exact_images_available:
        level = "not_applicable_exact_unwrapped_source"
    elif ratio < 0.5:
        level = "comfortably_safe"
    elif ratio < 0.8:
        level = "warning"
    else:
        level = "strong_warning"
    diagnostics = {
        "positions_convention": dataset.positions_convention,
        "reconstruction": reconstruction,
        "exact_image_information_available": exact_images_available,
        "max_fractional_step_mic": maximum_fractional,
        "max_cartesian_step_mic_A": maximum_cartesian,
        "minimum_cell_height_A": minimum_height,
        "unwrap_safety_ratio": ratio,
        "unwrap_safety_level": level,
        "interpretation": (
            "For wrapped sources this ratio is a heuristic, not proof that hidden "
            "multiple cell crossings did not occur between saved frames."
        ),
    }
    return continuous, diagnostics


def displacement_trajectory(
    dataset: TrajectoryDataset,
    *,
    mobile_indices: Iterable[int],
    drift_reference: str = "none",
    drift_indices: Iterable[int] | None = None,
    drift_mode: str = "mass_weighted_com",
    keep_raw: bool = True,
) -> dict[str, Any]:
    """Build raw/corrected mobile displacements with explicit drift semantics.

    ``keep_raw=False`` corrects the displacements in place and returns
    ``None`` for ``raw_mobile_displacements_A`` (the values of
    ``mobile_displacements_A`` are bit-identical either way).

    The native MSD centre definition is the mass-weighted center of mass
    (``drift_mode="mass_weighted_com"``); it is recorded alongside the
    arithmetic-mean definition used by the kinisi transport backend so a
    cross-backend comparison can check that both agree (task book PR-F).
    """

    mobile = dataset.select(indices=mobile_indices)
    continuous, diagnostics = unwrap_positions(dataset)
    reference = reference_indices(
        dataset,
        mobile=mobile,
        drift_reference=drift_reference,
        drift_indices=drift_indices,
    )
    drift = drift_displacement(
        continuous,
        reference=reference,
        masses=dataset.masses,
        drift_mode=drift_mode,
    )
    # Fancy indexing already makes the (frames, mobile, 3) copy; the origin is
    # subtracted in place (the same elementwise subtraction as before) so a
    # second trajectory-sized temporary is never allocated.
    raw_mobile_displacements = continuous[:, mobile]
    raw_mobile_displacements -= continuous[0, mobile]
    if len(reference) == 0:
        # No drift to remove: ``x - 0.0`` is ``x`` exactly, so share the array
        # instead of allocating a second trajectory-sized copy.
        corrected = raw_mobile_displacements
        if not keep_raw:
            raw_mobile_displacements = None
    elif keep_raw:
        corrected = raw_mobile_displacements - drift[:, None, :]
    else:
        # The caller does not need the uncorrected displacements: correct them
        # in place instead of holding both trajectory-sized arrays.
        raw_mobile_displacements -= drift[:, None, :]
        corrected = raw_mobile_displacements
        raw_mobile_displacements = None
    semantics = drift_semantics(
        drift_mode=drift_mode,
        drift_reference=drift_reference,
        reference=reference,
        symbols=dataset.symbols,
    )
    return {
        "continuous_positions_A": continuous,
        "raw_mobile_displacements_A": raw_mobile_displacements,
        "mobile_displacements_A": corrected,
        # ``None`` (not zeros) when no framework drift was computed, so the
        # artifact cannot be misread as "measured, and there was no drift".
        "framework_drift_A": drift if len(reference) else None,
        "mobile_indices": mobile,
        # ``mode`` keeps its historical meaning (the reference selection)
        # for downstream consumers; the centre definition is ``drift_mode``.
        "drift_correction": {
            **semantics,
            "mode": str(drift_reference).lower(),
        },
        "drift_semantics": semantics,
        "unwrap_diagnostics": diagnostics,
        "com_drift_diagnostics": system_com_drift_diagnostics(
            continuous,
            masses=dataset.masses,
            mobile=mobile,
            drift_reference=drift_reference,
        ),
    }


def direct_windowed_msd_components(displacements_A: np.ndarray) -> np.ndarray:
    """Reference O(T^2) windowed MSD for x/y/z independently."""

    positions = np.asarray(displacements_A, dtype=float)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("displacements_A must have shape (frames, atoms, 3)")
    result = np.empty((len(positions), 3), dtype=float)
    result[0] = 0.0
    for lag in range(1, len(positions)):
        delta = positions[lag:] - positions[:-lag]
        result[lag] = np.mean(delta**2, axis=(0, 1))
    return result


#: Working-memory target for one atom block of the FFT estimator.
_FFT_BLOCK_TARGET_BYTES = 512 * 1024**2


def fft_windowed_msd_components(
    displacements_A: np.ndarray, *, block_atoms: int | None = None
) -> np.ndarray:
    """FFT-accelerated windowed MSD matching the direct estimator.

    The estimator is a mean over atoms of independent per-atom windowed
    squared displacements, so atoms are processed in blocks and only the
    per-lag atom sums are accumulated. This keeps the same time-origin
    weighting and float64 precision while bounding the transform and
    autocorrelation intermediates by ``block_atoms`` instead of the whole
    trajectory. ``block_atoms=None`` chooses a block from a fixed memory target.
    """

    positions = np.asarray(displacements_A, dtype=float)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("displacements_A must have shape (frames, atoms, 3)")
    n_frames, n_atoms = positions.shape[0], positions.shape[1]
    if block_atoms is None:
        # complex rfft + product + irfft + squares/prefix, 3 axes, float64.
        per_atom_bytes = max(1, n_frames) * 3 * 8 * 12
        block_atoms = max(1, _FFT_BLOCK_TARGET_BYTES // per_atom_bytes)
    block_atoms = int(block_atoms)
    if block_atoms < 1:
        raise ValueError("block_atoms must be a positive integer")
    origins = (n_frames - np.arange(n_frames, dtype=float))[:, None, None]
    total = np.zeros((n_frames, 3), dtype=float)
    for lo in range(0, n_atoms, block_atoms):
        block = positions[:, lo : lo + block_atoms]
        transform = np.fft.rfft(block, n=2 * n_frames, axis=0)
        autocorrelation = np.fft.irfft(
            transform * np.conjugate(transform), n=2 * n_frames, axis=0
        )[:n_frames]
        del transform
        prefix = np.concatenate(
            (np.zeros((1, block.shape[1], 3)), np.cumsum(block**2, axis=0)),
            axis=0,
        )
        later_sum = prefix[n_frames][None] - prefix[:n_frames]
        earlier_sum = prefix[n_frames:0:-1]
        squared_displacement_sum = later_sum + earlier_sum - 2.0 * autocorrelation
        total += np.sum(squared_displacement_sum / origins, axis=1)
    result = total / n_atoms
    result[0] = 0.0
    # Roundoff can create values around -1e-14 at lag zero/very short lags.
    tolerance = np.finfo(float).eps * max(1.0, float(np.max(np.abs(result)))) * 100
    result[np.abs(result) < tolerance] = 0.0
    return result


def _non_empty(values: list[str | None]) -> list[str]:
    return [value for value in values if value]


def _axis_msd(components: np.ndarray, axes: str) -> np.ndarray:
    columns = [_AXIS_COLUMNS[axis] for axis in axes]
    return np.sum(components[:, columns], axis=1)


ALPHA_ESTIMATOR_VERSION = "mliport msd local exponent/2"
#: Defaults for the local estimator.  These are configuration, not universal
#: scientific thresholds (review section 2.4); every value is recorded in the
#: result and therefore in the analysis cache fingerprint.
ALPHA_WINDOW_DECADES_DEFAULT = 0.25
ALPHA_MIN_POINTS_DEFAULT = 5
ALPHA_MIN_ORIGINS_DEFAULT = 8
ALPHA_CONSISTENCY_BAND_DEFAULT = 0.2
ALPHA_SENSITIVITY_WINDOWS_DECADES = (0.15, 0.25, 0.4)

REGIME_INSUFFICIENT = "insufficient_information"
REGIME_NOT_DIFFUSIVE = "not_diffusive"
REGIME_CONSISTENT = "consistent_with_diffusion"


def _log_log_alpha(lag_ps: np.ndarray, msd_A2: np.ndarray) -> np.ndarray:
    """Raw per-point log-log derivative, NaN outside continuous valid runs.

    The derivative never crosses a gap: zero/negative/non-finite MSD values
    split the series into independent continuous segments, each with its own
    gradient (review AL-04).  No epsilon is added to zero values.
    """
    values, _reasons = _raw_alpha_with_reasons(lag_ps, msd_A2)
    return values


def _continuous_segments(valid: np.ndarray) -> list[tuple[int, int]]:
    """Half-open ``[start, stop)`` index runs where ``valid`` is True."""
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for index, ok in enumerate(np.asarray(valid, dtype=bool)):
        if ok and start is None:
            start = index
        elif not ok and start is not None:
            segments.append((start, index))
            start = None
    if start is not None:
        segments.append((start, len(valid)))
    return segments


def _raw_alpha_with_reasons(
    lag_ps: np.ndarray,
    msd_A2: np.ndarray,
    *,
    max_lag_ps: float | None = None,
) -> tuple[np.ndarray, list[str | None]]:
    lag = np.asarray(lag_ps, dtype=float)
    msd = np.asarray(msd_A2, dtype=float)
    result = np.full(msd.shape, np.nan, dtype=float)
    reasons: list[str | None] = [
        "lag must be positive" if not (t > 0) else None for t in lag
    ]
    positive = (lag > 0) & np.isfinite(msd) & (msd > 0)
    if max_lag_ps is not None:
        beyond = lag > float(max_lag_ps)
        positive &= ~beyond
        for index in range(len(msd)):
            if beyond[index]:
                reasons[index] = f"lag exceeds alpha_max_lag_ps={float(max_lag_ps):g}"
    for index in range(len(msd)):
        if not np.isfinite(msd[index]):
            reasons[index] = "non-finite MSD"
        elif msd[index] <= 0:
            reasons[index] = "zero or negative MSD (no epsilon added)"
    for start, stop in _continuous_segments(positive):
        if stop - start < 3:
            for index in range(start, stop):
                reasons[index] = (
                    "continuous positive segment has fewer than three points"
                )
            continue
        log_time = np.log(lag[start:stop])
        log_msd = np.log(msd[start:stop])
        result[start:stop] = np.gradient(log_msd, log_time)
        for index in range(start, stop):
            reasons[index] = None
    return result, reasons


def _local_quadrature_weights(log_time: np.ndarray) -> np.ndarray:
    """Local ``Δlog(t)`` quadrature weights for the current window (PR-H A01).

    The weight of a point depends only on the local log-time spacing, not on
    how many points the whole segment happens to place in its decade.  A
    linear lag grid therefore contributes an integral over log time instead of
    letting the densely packed long-lag tail dominate the regression by
    population.
    """
    x = np.asarray(log_time, dtype=float)
    if x.size < 2:
        return np.ones_like(x)
    edges = np.empty(x.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (x[:-1] + x[1:])
    edges[0] = x[0] - 0.5 * (x[1] - x[0])
    edges[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
    widths = np.diff(edges)
    return np.maximum(widths, np.finfo(float).tiny)


def _local_alpha_arrays(
    lag_ps: np.ndarray,
    msd_A2: np.ndarray,
    *,
    window_decades: float,
    min_points: int,
    max_lag_ps: float | None = None,
) -> dict[str, Any]:
    """Weighted local log-log regression with an explicit window width."""
    lag = np.asarray(lag_ps, dtype=float)
    msd = np.asarray(msd_A2, dtype=float)
    n_points = len(msd)
    alpha = np.full(n_points, np.nan, dtype=float)
    reasons: list[str | None] = [None] * n_points
    support = np.zeros(n_points, dtype=int)
    window_min = np.full(n_points, np.nan, dtype=float)
    window_max = np.full(n_points, np.nan, dtype=float)
    positive = (lag > 0) & np.isfinite(msd) & (msd > 0)
    if max_lag_ps is not None:
        beyond = lag > float(max_lag_ps)
        positive &= ~beyond
        for index in range(n_points):
            if beyond[index]:
                reasons[index] = f"lag exceeds alpha_max_lag_ps={float(max_lag_ps):g}"
    log_time = np.full(n_points, np.nan, dtype=float)
    log_msd = np.full(n_points, np.nan, dtype=float)
    log_time[positive] = np.log(lag[positive])
    log_msd[positive] = np.log(msd[positive])
    half_width = window_decades * np.log(10.0) / 2.0
    for start, stop in _continuous_segments(positive):
        segment = np.arange(start, stop)
        if len(segment) < min_points:
            for index in segment:
                reasons[index] = (
                    f"continuous segment has {len(segment)} points "
                    f"(< alpha_min_points={min_points})"
                )
            continue
        for index in segment:
            offsets = np.abs(log_time[segment] - log_time[index])
            selected = offsets <= half_width
            count = int(np.count_nonzero(selected))
            support[index] = count
            if count < min_points:
                reasons[index] = (
                    f"window contains {count} points (< alpha_min_points={min_points})"
                )
                continue
            x = log_time[segment][selected]
            y = log_msd[segment][selected]
            # Local quadrature weights: depends only on this window's spacing.
            weight = _local_quadrature_weights(x)
            if np.ptp(x) <= 0:
                reasons[index] = "window contains no log-time spread"
                continue
            design = np.column_stack([np.ones_like(x), x])
            root_weight = np.sqrt(weight)
            coefficients, *_ = np.linalg.lstsq(
                design * root_weight[:, None], y * root_weight, rcond=None
            )
            alpha[index] = float(coefficients[1])
            window_min[index] = float(np.exp(x.min()))
            window_max[index] = float(np.exp(x.max()))
    for index in range(n_points):
        if not np.isfinite(alpha[index]) and reasons[index] is None:
            reasons[index] = "point lies outside any continuous positive MSD segment"
    return {
        "alpha": alpha,
        "invalid_reason": reasons,
        "window_support_points": support,
        "window_lag_min_ps": window_min,
        "window_lag_max_ps": window_max,
    }


def alpha_local_analysis(
    lag_ps: np.ndarray,
    msd_A2: np.ndarray,
    *,
    time_origin_counts: np.ndarray | None = None,
    window_decades: float = ALPHA_WINDOW_DECADES_DEFAULT,
    min_points: int = ALPHA_MIN_POINTS_DEFAULT,
    min_origins: int = ALPHA_MIN_ORIGINS_DEFAULT,
    consistency_band: float = ALPHA_CONSISTENCY_BAND_DEFAULT,
    max_lag_ps: float | None = None,
    sensitivity_windows_decades: Iterable[float] = ALPHA_SENSITIVITY_WINDOWS_DECADES,
) -> dict[str, Any]:
    """Compute raw + local MSD log-log exponents with explicit validity.

    The raw pointwise derivative is kept for compatibility (and for consumers
    who want the un-smoothed signal) but is never the basis of a regime claim:
    the local fixed-window weighted regression carries ``alpha_local`` and the
    regime status.  No confidence interval is produced at all -- without
    independent replicates or validated time blocks a narrow interval would be
    fabricated (review section 2.4), so the fields are explicitly ``None``.
    """
    if window_decades <= 0:
        raise ValueError("alpha_window_decades must be positive")
    if min_points < 3:
        raise ValueError("alpha_min_points must be >= 3")
    if min_origins < 1:
        raise ValueError("alpha_min_origins must be >= 1")
    if consistency_band <= 0:
        raise ValueError("alpha_consistency_band must be positive")
    if max_lag_ps is not None and (not np.isfinite(max_lag_ps) or max_lag_ps <= 0):
        raise ValueError("alpha_max_lag_ps must be finite and positive when given")
    lag = np.asarray(lag_ps, dtype=float)
    msd = np.asarray(msd_A2, dtype=float)
    if lag.shape != msd.shape:
        raise ValueError("lag_ps and msd_A2 must have the same shape")
    if time_origin_counts is None:
        origins = np.full(lag.shape, np.nan, dtype=float)
    else:
        origins = np.asarray(time_origin_counts, dtype=float)
        if origins.shape != lag.shape:
            raise ValueError("time_origin_counts must match lag_ps shape")

    raw, raw_reasons = _raw_alpha_with_reasons(lag, msd, max_lag_ps=max_lag_ps)
    local = _local_alpha_arrays(
        lag,
        msd,
        window_decades=window_decades,
        min_points=min_points,
        max_lag_ps=max_lag_ps,
    )
    windows = sorted(
        {
            float(window_decades),
            *(float(window) for window in sensitivity_windows_decades),
        }
    )
    sensitivity: dict[float, np.ndarray] = {}
    for window in windows:
        sensitivity[window] = _local_alpha_arrays(
            lag,
            msd,
            window_decades=window,
            min_points=min_points,
            max_lag_ps=max_lag_ps,
        )["alpha"]
    stack = np.vstack([sensitivity[window] for window in windows])
    finite_stack = np.isfinite(stack)
    all_valid = np.all(finite_stack, axis=0)
    with np.errstate(invalid="ignore"):
        maxs = np.max(np.where(finite_stack, stack, -np.inf), axis=0)
        mins = np.min(np.where(finite_stack, stack, np.inf), axis=0)
    spread = np.where(all_valid, maxs - mins, np.nan)

    alpha_valid = np.isfinite(local["alpha"])
    regimes: list[str] = []
    reasons = list(local["invalid_reason"])
    for index in range(len(msd)):
        if (
            alpha_valid[index]
            and np.isfinite(origins[index])
            and origins[index] < min_origins
        ):
            # A window dominated by too few time origins carries insufficient
            # information even when the regression itself converged; time
            # origins are also not independent samples (review section 2.4).
            alpha_valid[index] = False
            reasons[index] = (
                f"only {int(origins[index])} time origins "
                f"(< alpha_min_origins={min_origins})"
            )
        if not alpha_valid[index]:
            regimes.append(REGIME_INSUFFICIENT)
            continue
        deviation = abs(float(local["alpha"][index]) - 1.0)
        unstable = bool(np.isfinite(spread[index]) and spread[index] > consistency_band)
        if deviation > consistency_band or unstable:
            regimes.append(REGIME_NOT_DIFFUSIVE)
        else:
            regimes.append(REGIME_CONSISTENT)

    return {
        "estimator_version": ALPHA_ESTIMATOR_VERSION,
        "parameters": {
            "window_decades": float(window_decades),
            "window_width_semantics": "full width in base-10 decades",
            "min_points": int(min_points),
            "min_origins": int(min_origins),
            "consistency_band": float(consistency_band),
            "weighting": ("local Δlog(t) quadrature weights inside the current window"),
            "sensitivity_windows_decades": windows,
            "max_lag_ps": None if max_lag_ps is None else float(max_lag_ps),
            "uncertainty_model": (
                "not_estimable: no independent replicates or validated time "
                "blocks were available, so no confidence interval is reported"
            ),
            "uncertainty_status": "not_estimable",
        },
        "alpha_raw": raw,
        "alpha_raw_valid": np.isfinite(raw),
        "alpha_raw_invalid_reason": raw_reasons,
        "alpha_local": local["alpha"],
        "alpha_valid": alpha_valid,
        "invalid_reason": reasons,
        "regime_status": regimes,
        "alpha_ci_low": None,
        "alpha_ci_high": None,
        "uncertainty_status": "not_estimable",
        "log_window_width_decades": float(window_decades),
        "window_lag_min_ps": local["window_lag_min_ps"],
        "window_lag_max_ps": local["window_lag_max_ps"],
        "window_support_points": local["window_support_points"],
        "alpha_window_range": spread,
        "time_origin_counts": origins,
        "time_origin_counts_are_not_independent_samples": True,
        "time_origin_counts_available": bool(np.any(np.isfinite(origins))),
        "sensitivity": {
            str(window): {
                "finite_fraction": float(np.mean(np.isfinite(values))),
                "finite_points": int(np.count_nonzero(np.isfinite(values))),
                "mean": (
                    float(np.mean(values[np.isfinite(values)]))
                    if np.any(np.isfinite(values))
                    else None
                ),
                "min": (
                    float(np.min(values[np.isfinite(values)]))
                    if np.any(np.isfinite(values))
                    else None
                ),
                "max": (
                    float(np.max(values[np.isfinite(values)]))
                    if np.any(np.isfinite(values))
                    else None
                ),
            }
            for window, values in sensitivity.items()
        },
    }


def _alpha_regime_summary(estimate: dict[str, Any]) -> dict[str, Any]:
    """Aggregate diagnostics that must accompany every regime statement."""
    regimes = list(estimate["regime_status"])
    total = max(1, len(regimes))
    counts = {
        regime: regimes.count(regime)
        for regime in (REGIME_INSUFFICIENT, REGIME_NOT_DIFFUSIVE, REGIME_CONSISTENT)
    }
    local = np.asarray(estimate["alpha_local"], dtype=float)
    finite_mask = np.isfinite(local)
    valid_mask = finite_mask & np.asarray(estimate["alpha_valid"], dtype=bool)
    # Every summary statistic is computed on finite & alpha_valid only; a
    # finite number that failed the validity contract must never enter a
    # summary or trend (task book PR-H A02).
    valid = local[valid_mask]
    origins = np.asarray(estimate["time_origin_counts"], dtype=float)
    origins_available = bool(estimate.get("time_origin_counts_available", False))
    if origins_available:
        known_origins = origins[np.isfinite(origins)]
        min_origins = float(estimate["parameters"]["min_origins"])
        fraction_with_few_origins = (
            float(np.mean(known_origins < min_origins)) if known_origins.size else None
        )
        origins_support_status = "known"
        origins_known_fraction = float(np.mean(np.isfinite(origins)))
    else:
        # NaN < threshold is False, so a naive computation would report 0%.
        fraction_with_few_origins = None
        origins_support_status = "unknown"
        origins_known_fraction = 0.0
    log_valid = valid_mask & (np.asarray(estimate["window_lag_min_ps"]) > 0)
    trend = None
    if np.count_nonzero(log_valid) >= 3:
        x = np.log(
            np.maximum(np.asarray(estimate["window_lag_max_ps"])[log_valid], 1e-300)
        )
        y = local[log_valid]
        if np.ptp(x) > 0:
            trend = float(np.polyfit(x, y, 1)[0])
    n_total = int(local.size)
    n_finite = int(np.count_nonzero(finite_mask))
    n_valid = int(np.count_nonzero(valid_mask))
    return {
        "estimator_version": estimate["estimator_version"],
        "parameters": estimate["parameters"],
        "regime_fractions": {regime: counts[regime] / total for regime in counts},
        "n_total": n_total,
        "n_finite": n_finite,
        "n_valid": n_valid,
        "valid_fraction": float(n_valid / n_total) if n_total else 0.0,
        "valid_points": n_valid,
        "alpha_local_mean": float(np.mean(valid)) if valid.size else None,
        "alpha_local_std": (float(np.std(valid, ddof=1)) if valid.size > 1 else None),
        "alpha_local_median": (float(np.median(valid)) if valid.size else None),
        "alpha_local_min": float(np.min(valid)) if valid.size else None,
        "alpha_local_max": float(np.max(valid)) if valid.size else None,
        "alpha_local_trend_per_log_time": trend,
        "alpha_window_range_max": (
            float(
                np.nanmax(
                    np.where(
                        valid_mask,
                        np.asarray(estimate["alpha_window_range"], dtype=float),
                        np.nan,
                    )
                )
            )
            if np.any(
                valid_mask
                & np.isfinite(np.asarray(estimate["alpha_window_range"], dtype=float))
            )
            else None
        ),
        "fraction_with_few_origins": fraction_with_few_origins,
        "origins_support_status": origins_support_status,
        "origins_known_fraction": origins_known_fraction,
        "time_origin_counts_are_not_independent_samples": True,
        "uncertainty_model": estimate["parameters"]["uncertainty_model"],
        "uncertainty_status": estimate["parameters"].get(
            "uncertainty_status", "not_estimable"
        ),
        "alpha_ci_low": None,
        "alpha_ci_high": None,
    }


def diagnostic_linear_diffusion_fit(
    lag_ps: np.ndarray,
    msd_A2: np.ndarray,
    *,
    axes: str,
    fit_start_ps: float,
    fit_stop_ps: float,
    time_origin_counts: np.ndarray | None = None,
    alpha_window_decades: float = ALPHA_WINDOW_DECADES_DEFAULT,
    alpha_min_points: int = ALPHA_MIN_POINTS_DEFAULT,
    alpha_min_origins: int = ALPHA_MIN_ORIGINS_DEFAULT,
    alpha_consistency_band: float = ALPHA_CONSISTENCY_BAND_DEFAULT,
    max_lag_ps: float | None = None,
    alpha_estimate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Explicit-range OLS diagnostic; not a publication uncertainty model.

    The linear OLS slope is retained for continuity, but the regime verdict
    now comes from the local log-log estimator: a constant MSD must never be
    reported as a credible diffusion coefficient just because ``R^2 == 1``
    (review AL-03).  ``insufficient_information``, ``not_diffusive`` and
    ``consistent_with_diffusion`` are separate states with the supporting
    valid fraction, alpha range, trend and window sensitivity attached.
    """

    if axes not in _VALID_AXES:
        raise ValueError("Invalid diffusion axes")
    if fit_start_ps < 0 or fit_stop_ps <= fit_start_ps:
        raise ValueError("fit_stop_ps must be greater than fit_start_ps >= 0")
    maximum_lag_ps = float(np.max(lag_ps))
    tolerance = max(1.0e-12, abs(maximum_lag_ps) * 1.0e-12)
    if fit_stop_ps > maximum_lag_ps + tolerance:
        raise ValueError(
            f"fit_stop_ps {fit_stop_ps:g} exceeds the maximum available lag "
            f"time {maximum_lag_ps:g} ps"
        )
    mask = (lag_ps >= fit_start_ps) & (lag_ps <= fit_stop_ps) & np.isfinite(msd_A2)
    if np.count_nonzero(mask) < 3:
        raise ValueError("Diagnostic diffusion fit requires at least three lag points")
    x = lag_ps[mask]
    y = msd_A2[mask]
    slope_A2_ps, intercept_A2 = np.polyfit(x, y, 1)
    predicted = slope_A2_ps * x + intercept_A2
    residual = float(np.sum((y - predicted) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    dimensions = len(axes)
    diffusion_A2_ps = slope_A2_ps / (2.0 * dimensions)
    diffusion_m2_s = diffusion_A2_fs_to_m2_s(diffusion_A2_ps / 1000.0)
    alpha = _log_log_alpha(lag_ps, msd_A2)
    finite_alpha = alpha[mask & np.isfinite(alpha)]

    if alpha_estimate is None:
        estimate = alpha_local_analysis(
            lag_ps,
            msd_A2,
            time_origin_counts=time_origin_counts,
            window_decades=alpha_window_decades,
            min_points=alpha_min_points,
            min_origins=alpha_min_origins,
            consistency_band=alpha_consistency_band,
        )
    else:
        estimate = alpha_estimate
    summary = _alpha_regime_summary(estimate)
    regimes = np.asarray(estimate["regime_status"], dtype=object)[mask]
    n_fit = int(np.count_nonzero(mask))
    consistent_fraction = float(np.mean(regimes == REGIME_CONSISTENT)) if n_fit else 0.0
    insufficient_fraction = (
        float(np.mean(regimes == REGIME_INSUFFICIENT)) if n_fit else 1.0
    )
    if insufficient_fraction > 0.5:
        regime_status = REGIME_INSUFFICIENT
    elif consistent_fraction > 0.5:
        regime_status = REGIME_CONSISTENT
    else:
        regime_status = REGIME_NOT_DIFFUSIVE

    constant_msd = (
        total <= np.finfo(float).eps * max(1.0, float(np.max(np.abs(y)))) ** 2
    )
    fit_informative = bool(n_fit >= alpha_min_points and not constant_msd)
    if constant_msd:
        interpretation = (
            "MSD is constant within the fit window: the R^2 value is not "
            "defined as evidence and the OLS slope is zero by construction"
        )
    elif not fit_informative:
        interpretation = (
            "too few fit points for a meaningful linear diagnostic; R^2 is "
            "descriptive only"
        )
    else:
        interpretation = (
            "descriptive OLS fit quality only; regime_status comes from the "
            "local log-log estimator"
        )
    fit_alpha = np.asarray(estimate["alpha_local"], dtype=float)[mask]
    fit_alpha_finite = fit_alpha[np.isfinite(fit_alpha)]
    return {
        "estimator": "diagnostic_linear_diffusion_fit",
        "estimator_version": ALPHA_ESTIMATOR_VERSION,
        "publication_grade": False,
        "axes": axes,
        "dimensions": dimensions,
        "fit_start_ps": float(fit_start_ps),
        "fit_stop_ps": float(fit_stop_ps),
        "actual_fit_start_ps": float(x[0]),
        "actual_fit_stop_ps": float(x[-1]),
        "fit_points": n_fit,
        "slope_A2_ps": float(slope_A2_ps),
        "intercept_A2": float(intercept_A2),
        "r_squared": 1.0 - residual / total if total > 0 else None,
        "r_squared_interpretation": interpretation,
        "fit_informative": fit_informative,
        "D_diagnostic_m2_s": diffusion_m2_s,
        "D_diagnostic_cm2_s": diffusion_m2_s_to_cm2_s(diffusion_m2_s),
        "self_diffusion_coefficient_m2_s": diffusion_m2_s,
        "self_diffusion_coefficient_cm2_s": diffusion_m2_s_to_cm2_s(diffusion_m2_s),
        "mean_log_log_alpha_in_fit": (
            float(np.mean(finite_alpha)) if len(finite_alpha) else None
        ),
        "alpha_local_mean_in_fit": (
            float(np.mean(fit_alpha_finite)) if fit_alpha_finite.size else None
        ),
        "alpha_local_valid_fraction_in_fit": (
            float(np.mean(np.asarray(estimate["alpha_valid"], dtype=bool)[mask]))
            if n_fit
            else 0.0
        ),
        "alpha_local_finite_fraction_in_fit": (
            float(np.mean(np.isfinite(fit_alpha))) if n_fit else 0.0
        ),
        "regime_status": regime_status,
        "regime_fractions_in_fit": {
            REGIME_INSUFFICIENT: insufficient_fraction,
            REGIME_NOT_DIFFUSIVE: (
                float(np.mean(regimes == REGIME_NOT_DIFFUSIVE)) if n_fit else 0.0
            ),
            REGIME_CONSISTENT: consistent_fraction,
        },
        "alpha_diagnostics": summary,
        "diffusive_regime_warning": regime_status != REGIME_CONSISTENT,
    }


def _no_framework_drift_notice(drift_correction: dict[str, Any]) -> str | None:
    """Make the uncorrected default visible instead of silent."""

    if str(drift_correction.get("mode")).lower() != "none":
        return None
    return (
        "No framework-drift correction was applied (--drift-reference none, "
        "the default); framework_drift_A is not computed. For solid "
        "electrolytes pass --drift-reference nonmobile --drift-mode "
        "mass_weighted_com, since framework recoil against the mobile-ion "
        "flux is not captured by the whole-system COM check."
    )


def _check_fit_window(fit_start_ps: float | None, fit_stop_ps: float | None) -> None:
    if (fit_start_ps is None) != (fit_stop_ps is None):
        raise ValueError(
            "Both fit_start_ps and fit_stop_ps are required for a diagnostic fit"
        )


def compute_msd_core(
    dataset: TrajectoryDataset,
    *,
    mobile_species: str | None = None,
    mobile_indices: Iterable[int] | None = None,
    axes: str | Iterable[str] = "xyz",
    drift_reference: str = "none",
    drift_indices: Iterable[int] | None = None,
    drift_mode: str = "mass_weighted_com",
    method: str = "fft",
    include_equilibration: bool = False,
    start: int | None = None,
    stop: int | None = None,
    stride: int = 1,
    alpha_window_decades: float = ALPHA_WINDOW_DECADES_DEFAULT,
    alpha_min_points: int = ALPHA_MIN_POINTS_DEFAULT,
    alpha_min_origins: int = ALPHA_MIN_ORIGINS_DEFAULT,
    alpha_consistency_band: float = ALPHA_CONSISTENCY_BAND_DEFAULT,
    alpha_max_lag_ps: float | None = None,
) -> dict[str, Any]:
    """The expensive, fit-independent part of an MSD analysis.

    Everything here depends only on the trajectory, the mobile selection, the
    drift policy, the estimator method and the local-exponent options -- not on
    the diagnostic fit window -- so it can be cached and reused when only
    ``fit_start_ps``/``fit_stop_ps`` change.
    """

    selected_axes = _normalize_axes(axes)
    view = dataset.analysis_view(
        include_equilibration=include_equilibration,
        start=start,
        stop=stop,
        stride=stride,
    )
    mobile = view.select(mobile_species, indices=mobile_indices)
    with phase("displacement_preparation"):
        prepared = displacement_trajectory(
            view,
            mobile_indices=mobile,
            drift_reference=drift_reference,
            drift_indices=drift_indices,
            drift_mode=drift_mode,
            keep_raw=False,
        )
    # Only the corrected displacements feed the estimator; release the other
    # trajectory-sized arrays before the transforms allocate theirs.
    prepared.pop("raw_mobile_displacements_A", None)
    prepared.pop("continuous_positions_A", None)
    displacements = prepared.pop("mobile_displacements_A")
    with phase("msd_estimator"):
        if method == "fft":
            components = fft_windowed_msd_components(displacements)
        elif method == "direct":
            components = direct_windowed_msd_components(displacements)
        else:
            raise ValueError("MSD method must be fft or direct")
    del displacements
    lag_ps = np.arange(view.nframes, dtype=float) * view.frame_interval_fs / 1000.0
    values = {axis: _axis_msd(components, axis) for axis in selected_axes}
    time_origin_counts = view.nframes - np.arange(view.nframes)
    with phase("alpha_local_exponent"):
        alpha = {axis: _log_log_alpha(lag_ps, values[axis]) for axis in selected_axes}
        alpha_estimates = {
            axis: alpha_local_analysis(
                lag_ps,
                values[axis],
                time_origin_counts=time_origin_counts,
                window_decades=alpha_window_decades,
                min_points=alpha_min_points,
                min_origins=alpha_min_origins,
                consistency_band=alpha_consistency_band,
                max_lag_ps=alpha_max_lag_ps,
            )
            for axis in selected_axes
        }
    alpha_diagnostics = {
        axis: _alpha_regime_summary(alpha_estimates[axis]) for axis in selected_axes
    }
    return {
        "lag_time_ps": lag_ps,
        "time_origin_counts": time_origin_counts,
        "components": components,
        "log_log_alpha_by_axes": alpha,
        "alpha_estimates_by_axes": alpha_estimates,
        "alpha_diagnostics_by_axes": alpha_diagnostics,
        "method": f"{method}_windowed_msd",
        "mobile_species": mobile_species,
        "mobile_indices": mobile,
        "selected_axes": selected_axes,
        "analysis_phase": "all" if include_equilibration else "production",
        "drift_correction": prepared["drift_correction"],
        "drift_semantics": prepared["drift_semantics"],
        "framework_drift_A": prepared["framework_drift_A"],
        "unwrap_diagnostics": prepared["unwrap_diagnostics"],
        "com_drift_diagnostics": prepared["com_drift_diagnostics"],
    }


def finalize_msd(
    core: dict[str, Any],
    *,
    fit_start_ps: float | None = None,
    fit_stop_ps: float | None = None,
    alpha_window_decades: float = ALPHA_WINDOW_DECADES_DEFAULT,
    alpha_min_points: int = ALPHA_MIN_POINTS_DEFAULT,
    alpha_min_origins: int = ALPHA_MIN_ORIGINS_DEFAULT,
    alpha_consistency_band: float = ALPHA_CONSISTENCY_BAND_DEFAULT,
    alpha_max_lag_ps: float | None = None,
) -> dict[str, Any]:
    """Apply the (cheap) diagnostic fit to a computed or cached MSD core."""

    _check_fit_window(fit_start_ps, fit_stop_ps)
    selected_axes = tuple(core["selected_axes"])
    components = core["components"]
    lag_ps = core["lag_time_ps"]
    time_origin_counts = core["time_origin_counts"]
    values = {axis: _axis_msd(components, axis) for axis in selected_axes}
    alpha_estimates = core["alpha_estimates_by_axes"]
    if fit_start_ps is None:
        fit_window = None
        fits: dict[str, dict[str, Any]] = {}
    else:
        fit_window = {"start": float(fit_start_ps), "stop": float(fit_stop_ps)}
        with phase("diagnostic_fit"):
            fits = {
                axis: diagnostic_linear_diffusion_fit(
                    lag_ps,
                    values[axis],
                    axes=axis,
                    fit_start_ps=fit_start_ps,
                    fit_stop_ps=fit_stop_ps,
                    time_origin_counts=time_origin_counts,
                    alpha_window_decades=alpha_window_decades,
                    alpha_min_points=alpha_min_points,
                    alpha_min_origins=alpha_min_origins,
                    alpha_consistency_band=alpha_consistency_band,
                    max_lag_ps=alpha_max_lag_ps,
                    # The fit's own local-exponent call uses the same options
                    # and the same MSD, so it is reused instead of recomputed
                    # -- except when ``alpha_max_lag_ps`` is set: the fit's
                    # internal call has never applied that limit, and reuse
                    # would change its result.
                    alpha_estimate=(
                        alpha_estimates[axis] if alpha_max_lag_ps is None else None
                    ),
                )
                for axis in selected_axes
            }
    return {
        "lag_time_ps": lag_ps,
        "time_origin_counts": time_origin_counts,
        "time_origin_counts_are_not_independent_samples": True,
        "msd_x_A2": components[:, 0],
        "msd_y_A2": components[:, 1],
        "msd_z_A2": components[:, 2],
        "msd_by_axes_A2": values,
        "log_log_alpha_by_axes": core["log_log_alpha_by_axes"],
        "alpha_estimates_by_axes": alpha_estimates,
        "alpha_diagnostics_by_axes": core["alpha_diagnostics_by_axes"],
        "alpha_estimator_version": ALPHA_ESTIMATOR_VERSION,
        "fit_window_ps": fit_window,
        "diagnostic_linear_diffusion_fits": fits,
        "method": core["method"],
        "mobile_species": core["mobile_species"],
        "mobile_indices": core["mobile_indices"],
        "selected_axes": selected_axes,
        "analysis_phase": core["analysis_phase"],
        "drift_correction": core["drift_correction"],
        "drift_semantics": core["drift_semantics"],
        "framework_drift_A": core["framework_drift_A"],
        "unwrap_diagnostics": core["unwrap_diagnostics"],
        "com_drift_diagnostics": core["com_drift_diagnostics"],
        "warnings": _non_empty(
            [
                core["com_drift_diagnostics"]["warning"],
                _no_framework_drift_notice(core["drift_correction"]),
            ]
        ),
    }


def calculate_msd(
    dataset: TrajectoryDataset,
    *,
    mobile_species: str | None = None,
    mobile_indices: Iterable[int] | None = None,
    axes: str | Iterable[str] = "xyz",
    drift_reference: str = "none",
    drift_indices: Iterable[int] | None = None,
    drift_mode: str = "mass_weighted_com",
    method: str = "fft",
    include_equilibration: bool = False,
    start: int | None = None,
    stop: int | None = None,
    stride: int = 1,
    fit_start_ps: float | None = None,
    fit_stop_ps: float | None = None,
    alpha_window_decades: float = ALPHA_WINDOW_DECADES_DEFAULT,
    alpha_min_points: int = ALPHA_MIN_POINTS_DEFAULT,
    alpha_min_origins: int = ALPHA_MIN_ORIGINS_DEFAULT,
    alpha_consistency_band: float = ALPHA_CONSISTENCY_BAND_DEFAULT,
    alpha_max_lag_ps: float | None = None,
) -> dict[str, Any]:
    """Calculate directional MSD, alpha estimates and an optional diagnostic fit.

    ``log_log_alpha_by_axes`` keeps its historical meaning (the raw per-point
    log-log derivative, now computed per continuous valid segment).  The
    ``alpha_estimates_by_axes`` / ``alpha_diagnostics_by_axes`` fields carry
    the explicitly named local estimator, its validity, window support and
    regime status; the new parameters are part of the analysis request and
    therefore of the cache fingerprint.
    """

    _check_fit_window(fit_start_ps, fit_stop_ps)
    core = compute_msd_core(
        dataset,
        mobile_species=mobile_species,
        mobile_indices=mobile_indices,
        axes=axes,
        drift_reference=drift_reference,
        drift_indices=drift_indices,
        drift_mode=drift_mode,
        method=method,
        include_equilibration=include_equilibration,
        start=start,
        stop=stop,
        stride=stride,
        alpha_window_decades=alpha_window_decades,
        alpha_min_points=alpha_min_points,
        alpha_min_origins=alpha_min_origins,
        alpha_consistency_band=alpha_consistency_band,
        alpha_max_lag_ps=alpha_max_lag_ps,
    )
    return finalize_msd(
        core,
        fit_start_ps=fit_start_ps,
        fit_stop_ps=fit_stop_ps,
        alpha_window_decades=alpha_window_decades,
        alpha_min_points=alpha_min_points,
        alpha_min_origins=alpha_min_origins,
        alpha_consistency_band=alpha_consistency_band,
        alpha_max_lag_ps=alpha_max_lag_ps,
    )


def calculate_msd_cached(
    load_dataset: Callable[[], TrajectoryDataset],
    *,
    cache: MsdCoreCache | None,
    refresh: bool = False,
    fit_start_ps: float | None = None,
    fit_stop_ps: float | None = None,
    **core_options: Any,
) -> dict[str, Any]:
    """``calculate_msd`` that reuses a cached fit-independent core.

    ``core_options`` are exactly the :func:`compute_msd_core` options (their
    values define the cache key the caller built); only the fit window may
    differ between a cached and a fresh call. The trajectory is loaded lazily,
    so a cache hit does not read it at all. ``refresh=True`` ignores any cached
    entry and rewrites it.
    """

    _check_fit_window(fit_start_ps, fit_stop_ps)
    core = None
    if cache is not None and not refresh:
        with phase("msd_core_cache_lookup"):
            core = cache.load()
    hit = core is not None
    if core is None:
        core = compute_msd_core(load_dataset(), **core_options)
        if cache is not None:
            with phase("msd_core_cache_store"):
                cache.store(core)
    alpha_options = {
        name: core_options[name]
        for name in (
            "alpha_window_decades",
            "alpha_min_points",
            "alpha_min_origins",
            "alpha_consistency_band",
            "alpha_max_lag_ps",
        )
        if name in core_options
    }
    result = finalize_msd(
        core, fit_start_ps=fit_start_ps, fit_stop_ps=fit_stop_ps, **alpha_options
    )
    result["core_cache"] = {
        "enabled": cache is not None,
        "hit": hit,
        "key": None if cache is None else cache.key,
    }
    return result

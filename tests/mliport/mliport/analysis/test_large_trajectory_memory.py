"""Memory behaviour of large-trajectory MSD (issue #137).

Loading only the selected frames, loading without a second copy, in-place
displacement correction and blocked COM diagnostics must not change a single
number; the pre-flight check must refuse before reading; stale ``running``
entries left by a killed process must be reaped.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io.trajectory import Trajectory

import mliport.analysis.drift as drift_module
import mliport.analysis.memory_budget as memory_budget
from mliport.analysis import TrajectoryDataset
from mliport.analysis.memory_budget import (
    MemoryBudgetError,
    check_msd_memory,
    estimate_msd_memory,
)
from mliport.analysis.msd import calculate_msd, displacement_trajectory
from mliport.analysis.runner import reap_stale_running_jobs, run_analysis
from mliport.analysis.schema import AnalysisRequest


def _write_traj(
    path,
    *,
    n_frames=37,
    n_atoms=12,
    momenta=False,
    wrapped=False,
    interval_fs=5.0,
    seed=3,
    energy=True,
):
    rng = np.random.default_rng(seed)
    cell = 20.0
    start = rng.uniform(1.0, cell - 1.0, size=(n_atoms, 3))
    walk = np.cumsum(rng.normal(size=(n_frames, n_atoms, 3)) * 0.4, axis=0)
    drift = np.cumsum(rng.normal(size=(n_frames, 1, 3)) * 0.05, axis=0)
    symbols = ["Li"] * (n_atoms // 2) + ["S"] * (n_atoms - n_atoms // 2)
    with Trajectory(path, "w") as writer:
        for index in range(n_frames):
            positions = start + walk[index] + drift[index]
            if wrapped:
                positions = positions % cell
            atoms = Atoms(symbols, positions=positions, cell=[cell] * 3, pbc=True)
            if momenta:
                atoms.set_momenta(rng.normal(size=(n_atoms, 3)) * 0.1)
            if energy:
                atoms.calc = SinglePointCalculator(atoms, energy=-1.0 - 0.01 * index)
            atoms.info["mliport_step"] = index * 5
            atoms.info["mliport_time_fs"] = float(index * interval_fs)
            atoms.info["mliport_phase"] = "production"
            writer.write(atoms)


def _load(path, **kwargs):
    return TrajectoryDataset.load(path, positions_convention="unwrapped", **kwargs)


def _same(left, right):
    assert type(left) is type(right)
    if isinstance(left, np.ndarray):
        assert left.dtype == right.dtype and left.shape == right.shape
        assert np.array_equal(left, right, equal_nan=left.dtype.kind == "f")
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _same(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("momenta", [False, True])
@pytest.mark.parametrize("selection", [(3, 35, 4), (None, None, 3), (5, None, 1)])
def test_selection_at_load_equals_slicing_after_load(tmp_path, momenta, selection):
    path = tmp_path / "t.traj"
    _write_traj(path, momenta=momenta)
    start, stop, stride = selection
    full = _load(path)
    expected = full.slice_frames(
        full.frame_indices(
            start=start, stop=stop, stride=stride, include_equilibration=True
        )
    )
    loaded = _load(path, frame_selection=selection)
    assert loaded.nframes == expected.nframes
    for name in (
        "positions",
        "cells",
        "times_fs",
        "steps",
        "phases",
        "frame_interval_fs",
        "frame_stride_steps",
        "velocities",
        "temperature_K",
        "potential_energy_eV",
        "kinetic_energy_eV",
        "total_energy_eV",
        "volumes_A3",
        "thermodynamics",
    ):
        _same(getattr(loaded, name), getattr(expected, name))
    assert loaded.metadata["transformations"] == expected.metadata["transformations"]


def test_selection_rejects_what_frame_indices_rejects(tmp_path):
    path = tmp_path / "t.traj"
    _write_traj(path, n_frames=10)
    for selection in [(0, 11, 1), (5, 5, 1), (-1, None, 1), (0, None, 0)]:
        with pytest.raises(ValueError):
            _load(path, frame_selection=selection)


def test_velocities_can_be_omitted_without_changing_thermodynamics(tmp_path):
    path = tmp_path / "t.traj"
    _write_traj(path, momenta=True)
    with_velocities = _load(path)
    without = _load(path, keep_velocities=False)
    assert with_velocities.velocities is not None
    assert without.velocities is None
    _same(without.temperature_K, with_velocities.temperature_K)
    _same(without.kinetic_energy_eV, with_velocities.kinetic_energy_eV)
    _same(without.positions, with_velocities.positions)


def test_loading_does_not_hold_two_copies_of_the_trajectory(tmp_path):
    path = tmp_path / "t.traj"
    # No calculator: ASE's calculator/atoms reference cycles would be counted
    # as live memory until the garbage collector runs.
    _write_traj(path, n_frames=400, n_atoms=500, energy=False)
    positions_bytes = 400 * 500 * 3 * 8
    tracemalloc.start()
    try:
        dataset = _load(path)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert dataset.positions.nbytes == positions_bytes
    assert peak < 1.4 * positions_bytes


def test_even_frame_selection_is_a_view_not_a_copy(tmp_path):
    path = tmp_path / "t.traj"
    _write_traj(path)
    dataset = _load(path)
    view = dataset.slice_frames(range(2, 30, 3))
    assert np.shares_memory(view.positions, dataset.positions)
    assert not view.positions.flags.writeable
    irregular = dataset.slice_frames([0, 1, 5, 6])
    assert not np.shares_memory(irregular.positions, dataset.positions)


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("reference", ["none", "nonmobile"])
def test_in_place_correction_is_bit_identical(tmp_path, wrapped, reference):
    path = tmp_path / "t.traj"
    _write_traj(path, wrapped=wrapped)
    dataset = TrajectoryDataset.load(
        path, positions_convention="wrapped" if wrapped else "unwrapped"
    )
    mobile = dataset.select("Li")
    kept = displacement_trajectory(
        dataset, mobile_indices=mobile, drift_reference=reference, keep_raw=True
    )
    lean = displacement_trajectory(
        dataset, mobile_indices=mobile, drift_reference=reference, keep_raw=False
    )
    assert lean["raw_mobile_displacements_A"] is None
    assert np.array_equal(
        kept["mobile_displacements_A"], lean["mobile_displacements_A"]
    )
    # The documented definition, written the long way.
    continuous = kept["continuous_positions_A"]
    raw = continuous[:, mobile] - continuous[0, mobile]
    assert np.array_equal(kept["raw_mobile_displacements_A"], raw)


def test_blocked_com_diagnostics_equal_the_whole_array_formula(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    positions = np.cumsum(rng.normal(size=(23, 9, 3)), axis=0)
    masses = rng.uniform(1.0, 30.0, size=9)
    mobile = np.array([1, 4, 5])
    expected_com = np.average(positions, axis=1, weights=masses)
    expected_sq = np.sum((expected_com - expected_com[0]) ** 2, axis=1)
    mobile_disp = positions[:, mobile] - positions[0, mobile]
    expected_msd = np.mean(np.sum(mobile_disp**2, axis=2), axis=1)
    monkeypatch.setattr(drift_module, "_BLOCK_TARGET_BYTES", 1)  # one frame / block
    result = drift_module.system_com_drift_diagnostics(
        positions, masses=masses, mobile=mobile, drift_reference="none"
    )
    assert result["system_com_max_displacement_A"] == float(np.sqrt(expected_sq.max()))
    assert result["mobile_msd_final_A2"] == float(expected_msd[-1])
    assert result["system_com_final_displacement_A"] == float(np.sqrt(expected_sq[-1]))


@pytest.mark.parametrize(
    "options",
    [
        {"stride": 3},
        {"start": 4, "stop": 30},
        {"start": 4, "stop": 31, "stride": 5},
    ],
)
@pytest.mark.parametrize("method", ["fft", "direct"])
def test_runner_selection_matches_dataset_api(tmp_path, options, method):
    path = tmp_path / "t.traj"
    _write_traj(path, momenta=True)
    outcome = run_analysis(
        AnalysisRequest(
            "msd",
            path,
            {
                "mobile_species": "Li",
                "positions_convention": "unwrapped",
                "drift_reference": "nonmobile",
                "method": method,
                **options,
            },
        )
    )
    reference = calculate_msd(
        _load(path),
        mobile_species="Li",
        drift_reference="nonmobile",
        method=method,
        **options,
    )
    result = outcome["results"]
    stored = (
        np.load if False else None
    )  # arrays may be spilled to disk; compare via API
    del stored
    for axis in ("x", "y", "z"):
        got = np.asarray(result[f"msd_{axis}_A2"])
        assert np.array_equal(got, reference[f"msd_{axis}_A2"])
    assert np.array_equal(np.asarray(result["lag_time_ps"]), reference["lag_time_ps"])


def test_stride_is_part_of_the_recorded_request(tmp_path):
    path = tmp_path / "t.traj"
    _write_traj(path)
    common = {"mobile_species": "Li", "positions_convention": "unwrapped"}
    coarse = run_analysis(AnalysisRequest("msd", path, {**common, "stride": 2}))
    fine = run_analysis(AnalysisRequest("msd", path, common))
    assert coarse["analysis_id"] != fine["analysis_id"]
    request = json.loads(
        (
            tmp_path / "analysis" / "msd" / coarse["analysis_id"] / "request.json"
        ).read_text()
    )
    assert request["parameters"]["stride"] == 2
    lag = np.asarray(coarse["results"]["lag_time_ps"])
    assert lag[1] == pytest.approx(2 * 5.0 / 1000.0)


def test_estimate_scales_with_frames_and_atoms():
    small = estimate_msd_memory(frames=1000, atoms=100, mobile_atoms=50)
    large = estimate_msd_memory(frames=2000, atoms=100, mobile_atoms=50)
    assert large.positions_bytes == pytest.approx(2 * small.positions_bytes, rel=0.01)
    wrapped = estimate_msd_memory(frames=1000, atoms=100, mobile_atoms=50, wrapped=True)
    assert wrapped.total_bytes > small.total_bytes


def test_issue_137_case_is_refused_with_actionable_message():
    # 177 ns trajectory from the report on a 27 GB machine.
    with pytest.raises(MemoryBudgetError) as caught:
        check_msd_memory(
            frames=35401,
            atoms=26624,
            mobile_atoms=12288,
            available_bytes=26 * 1024**3,
        )
    message = str(caught.value)
    assert "--stride 2" in message
    assert "--start-frame" in message
    assert "Nothing was read" in message


def test_fitting_analysis_and_disabled_check_pass(monkeypatch):
    check_msd_memory(frames=100, atoms=50, mobile_atoms=10, available_bytes=10**10)
    monkeypatch.setenv(memory_budget.DISABLE_ENV, "off")
    check_msd_memory(frames=10**6, atoms=10**5, mobile_atoms=10**4, available_bytes=1)


def test_runner_refuses_before_reading_any_frame(tmp_path, monkeypatch):
    path = tmp_path / "t.traj"
    _write_traj(path)
    monkeypatch.setattr(memory_budget, "available_memory_bytes", lambda: 1024)

    def _fail(*args, **kwargs):
        raise AssertionError("trajectory must not be read")

    monkeypatch.setattr(TrajectoryDataset, "load", _fail)
    with pytest.raises(MemoryBudgetError):
        run_analysis(
            AnalysisRequest(
                "msd",
                path,
                {"mobile_species": "Li", "positions_convention": "unwrapped"},
            )
        )
    index = json.loads((tmp_path / "analysis" / "index.json").read_text())
    (record,) = index["jobs"].values()
    assert record["status"] == "failed"
    assert "needs about" in record["error"]


def _dead_pid() -> int:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


def test_stale_running_jobs_are_reaped(tmp_path):
    root = tmp_path / "analysis"
    root.mkdir()
    host = platform.node()
    jobs = {
        "dead": {"status": "running", "pid": _dead_pid(), "host": host},
        "alive": {"status": "running", "pid": __import__("os").getpid(), "host": host},
        "elsewhere": {"status": "running", "pid": _dead_pid(), "host": host + "-x"},
        "legacy": {"status": "running"},
        "done": {"status": "success", "pid": _dead_pid(), "host": host},
    }
    (root / "index.json").write_text(
        json.dumps({"schema": "mliport.analysis-index/2", "jobs": jobs})
    )
    assert reap_stale_running_jobs(root) == ["dead"]
    after = json.loads((root / "index.json").read_text())["jobs"]
    assert after["dead"]["status"] == "failed"
    assert "no longer exists" in after["dead"]["error"]
    assert after["alive"]["status"] == "running"
    assert after["elsewhere"]["status"] == "running"
    assert after["legacy"]["status"] == "running"
    assert after["done"]["status"] == "success"
    assert reap_stale_running_jobs(root) == []


def test_new_analysis_reaps_stale_entries_of_the_same_output_root(tmp_path):
    path = tmp_path / "t.traj"
    _write_traj(path)
    root = tmp_path / "analysis"
    root.mkdir()
    (root / "index.json").write_text(
        json.dumps(
            {
                "schema": "mliport.analysis-index/2",
                "jobs": {
                    "killed": {
                        "status": "running",
                        "pid": _dead_pid(),
                        "host": platform.node(),
                    }
                },
            }
        )
    )
    run_analysis(
        AnalysisRequest(
            "msd", path, {"mobile_species": "Li", "positions_convention": "unwrapped"}
        )
    )
    jobs = json.loads((root / "index.json").read_text())["jobs"]
    assert jobs["killed"]["status"] == "failed"

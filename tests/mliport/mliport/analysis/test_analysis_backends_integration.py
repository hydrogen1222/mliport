"""Real optional-backend integration and synthetic collective known answers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from mliport.analysis.dataset import TrajectoryDataset
from mliport.analysis.electrolyte import gemdat_electrolyte
from mliport.analysis.transport import kinisi_transport

gemdat = pytest.importorskip("gemdat")
kinisi = pytest.importorskip("kinisi")
pytest.importorskip("scipp")


def _brownian_dataset(
    mode: str,
    *,
    seed: int,
    n_frames: int,
    n_particles: int = 32,
    frame_interval_fs: float = 10.0,
) -> TrajectoryDataset:
    """Build paired Brownian walkers with a known collective ordering."""

    rng = np.random.default_rng(seed)
    n_steps = n_frames - 1
    if mode == "independent":
        increments = rng.normal(scale=0.03, size=(n_steps, n_particles, 3))
    else:
        if n_particles % 2:
            raise ValueError("Correlated Brownian fixtures require particle pairs")
        n_pairs = n_particles // 2
        common = rng.normal(scale=0.03, size=(n_steps, n_pairs, 3))
        noise = rng.normal(scale=0.006, size=(n_steps, n_pairs, 2, 3))
        if mode == "positive":
            paired = np.stack(
                (common + noise[:, :, 0], common + noise[:, :, 1]), axis=2
            )
        elif mode == "anti":
            paired = np.stack(
                (common + noise[:, :, 0], -common + noise[:, :, 1]), axis=2
            )
        else:
            raise ValueError(f"Unknown Brownian mode: {mode}")
        increments = paired.reshape(n_steps, n_particles, 3)
    positions = np.concatenate(
        (np.zeros((1, n_particles, 3)), np.cumsum(increments, axis=0)), axis=0
    )
    positions += 100.0
    frames = [
        Atoms(
            f"Li{n_particles}",
            positions=frame,
            cell=[200.0, 200.0, 200.0],
            pbc=True,
        )
        for frame in positions
    ]
    return TrajectoryDataset.from_frames(
        frames,
        times_fs=np.arange(n_frames, dtype=float) * frame_interval_fs,
        positions_convention="unwrapped",
    )


def _run_collective(
    dataset: TrajectoryDataset, *, jump_diffusion: bool = False
) -> dict:
    return kinisi_transport(
        dataset,
        mobile_species="Li",
        ionic_charge_e=1,
        fit_start_ps=2.0,
        lag_step_ps=0.5,
        lag_stop_ps=10.0,
        temperature_K=600.0,
        collective_conductivity=True,
        jump_diffusion=jump_diffusion,
        random_seed=4,
        n_samples=20,
        n_walkers=16,
        n_burn=10,
        n_thin=1,
    )


@pytest.fixture(scope="module")
def independent_transport() -> dict:
    dataset = _brownian_dataset("independent", seed=123, n_frames=5000, n_particles=32)
    return _run_collective(dataset, jump_diffusion=True)


def test_real_kinisi_conductivity_and_jump_analyzers_smoke(
    independent_transport,
) -> None:
    from kinisi.analyze import ConductivityAnalyzer, JumpDiffusionAnalyzer

    assert ConductivityAnalyzer.__module__.startswith("kinisi.")
    assert JumpDiffusionAnalyzer.__module__.startswith("kinisi.")
    assert independent_transport["collective_conductivity"]["backend"] == "kinisi"
    jump_mean = independent_transport["jump_diffusion"]["D_J_posterior_m2_s"]["mean"]
    assert np.isfinite(jump_mean) and jump_mean > 0


def test_independent_brownian_haven_is_approximately_one(
    independent_transport,
) -> None:
    haven = independent_transport["haven_ratio"]["point_estimate"]
    assert haven == pytest.approx(1.0, rel=0.3)


@pytest.mark.parametrize(
    ("mode", "ordering"),
    [("positive", "greater"), ("anti", "less")],
)
def test_correlated_brownian_collective_conductivity_ordering(mode, ordering) -> None:
    result = _run_collective(
        _brownian_dataset(mode, seed=2, n_frames=2000, n_particles=32)
    )
    sigma_collective = result["collective_conductivity"][
        "sigma_collective_posterior_S_m"
    ]["mean"]
    sigma_ne = result["nernst_einstein"]["sigma_NE_tracer_posterior_S_m"]["mean"]
    if ordering == "greater":
        assert sigma_collective > 1.4 * sigma_ne
    else:
        assert sigma_collective < 0.2 * sigma_ne


def test_safe_point_01_ps_downsampling_preserves_long_time_transport() -> None:
    dense = _brownian_dataset("independent", seed=321, n_frames=5000, n_particles=32)
    sparse_positions = dense.positions[::10]
    sparse_frames = [
        Atoms(
            "Li32",
            positions=frame,
            cell=[200.0, 200.0, 200.0],
            pbc=True,
        )
        for frame in sparse_positions
    ]
    sparse = TrajectoryDataset.from_frames(
        sparse_frames,
        times_fs=np.arange(len(sparse_frames), dtype=float) * 100.0,
        positions_convention="unwrapped",
    )
    dense_result = _run_collective(dense)
    sparse_result = _run_collective(sparse)

    dense_d = dense_result["tracer_diffusion"]["D_posterior_m2_s"]["mean"]
    sparse_d = sparse_result["tracer_diffusion"]["D_posterior_m2_s"]["mean"]
    dense_sigma = dense_result["collective_conductivity"][
        "sigma_collective_posterior_S_m"
    ]["mean"]
    sparse_sigma = sparse_result["collective_conductivity"][
        "sigma_collective_posterior_S_m"
    ]["mean"]
    assert sparse_d == pytest.approx(dense_d, rel=0.1)
    assert sparse_sigma == pytest.approx(dense_sigma, rel=0.1)


def test_real_gemdat_mechanism_integration_smoke(tmp_path: Path) -> None:
    from pymatgen.core import Lattice, Structure

    pattern = np.r_[
        np.full(5, 2.0),
        [1.0, 0.0, -1.0],
        np.full(5, -2.0),
        [-1.0, 0.0, 1.0],
        np.full(5, 2.0),
    ]
    x_positions = np.tile(pattern, 30)[:500]
    frames = [
        Atoms(
            "LiS",
            positions=[[x, 5.0, 5.0], [5.0, 1.0, 1.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
        for x in x_positions
    ]
    dataset = TrajectoryDataset.from_frames(
        frames,
        times_fs=np.arange(len(frames), dtype=float) * 100.0,
        positions_convention="unwrapped",
    )
    sites_path = tmp_path / "li_sites.cif"
    Structure(
        Lattice.cubic(10.0),
        ["Li", "Li"],
        [[0.2, 0.5, 0.5], [0.8, 0.5, 0.5]],
    ).to(filename=str(sites_path))

    result = gemdat_electrolyte(
        dataset,
        mobile_species="Li",
        sites_path=sites_path,
        temperature_K=600.0,
        resolution_A=1.0,
        site_radius_A=0.8,
        minimal_residence=2,
        percolation_axes="x",
    )

    assert result.summary["backend"] == "GEMDAT"
    assert result.summary["gemdat_version"].startswith("1.")
    assert result.summary["number_of_jumps"] > 0
    assert "residence_time_ps" in result.tables["residence_times"].columns
    assert "jump_distance_A" in result.tables["jumps"].columns
    assert "jump_rate_s^-1" in result.tables["jump_rates"].columns
    np.testing.assert_allclose(result.tables["jumps"]["jump_distance_A"], 4.0)
    assert all(
        "path_integrated_free_energy_eV" not in path for path in result.paths.values()
    )


def test_real_gemdat_immobile_trajectory_is_a_physical_no_events(
    tmp_path: Path,
) -> None:
    """Upstream's empty event collection must only be accepted when it is true.

    Real GEMDAT 1.x raises ``need at least one array to concatenate`` for a
    trajectory without transitions.  The adapter may only relabel that as
    ``no_events`` because an independent nearest-site check agrees, so this
    known answer fails if the cross-check is fed mixed coordinate frames or a
    non-minimum image.
    """

    from pymatgen.core import Lattice, Structure

    frames = [
        Atoms(
            "LiS",
            positions=[[2.0, 5.0, 5.0], [5.0, 1.0, 1.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
        for _ in range(50)
    ]
    dataset = TrajectoryDataset.from_frames(
        frames,
        times_fs=np.arange(len(frames), dtype=float) * 100.0,
        positions_convention="unwrapped",
    )
    sites_path = tmp_path / "li_sites.cif"
    Structure(
        Lattice.cubic(10.0),
        ["Li", "Li"],
        [[0.2, 0.5, 0.5], [0.8, 0.5, 0.5]],
    ).to(filename=str(sites_path))

    result = gemdat_electrolyte(
        dataset,
        mobile_species="Li",
        sites_path=sites_path,
        temperature_K=600.0,
        resolution_A=1.0,
        site_radius_A=0.8,
        percolation_axes="x",
    )

    assert result.summary["gemdat_transition_status"] == "no_events"
    assert result.summary["gemdat_transition_error"]["type"] == "ValueError"
    assert result.summary["number_of_jumps"] == 0
    assert result.summary["transition_events"] == 0
    np.testing.assert_array_equal(
        result.arrays["jump_matrix"], np.zeros((2, 2), dtype=int)
    )


def test_short_trajectory_publication_grade_is_not_a_convergence_claim() -> None:
    """``publication_grade=True`` must not be readable as "publishable".

    A 30-frame (2.9 ps) trajectory is far too short for a converged transport
    estimate, yet the exact-displacement adapter is verified, so the flag is
    ``True``.  The result therefore has to state that statistical adequacy was
    not assessed.
    """

    dataset = _brownian_dataset(
        "independent", seed=7, n_frames=30, n_particles=4, frame_interval_fs=100.0
    )
    result = kinisi_transport(
        dataset,
        mobile_species="Li",
        ionic_charge_e=1,
        fit_start_ps=0.0,
        lag_step_ps=0.2,
        lag_stop_ps=2.0,
        temperature_K=600.0,
        random_seed=1,
        n_samples=20,
        n_walkers=8,
        n_burn=10,
        n_thin=1,
    )
    assert result["publication_grade"] is True
    assert (
        "does not assert statistical convergence" in result["publication_grade_scope"]
    )
    assert result["quality"]["statistical_adequacy"] == "not_assessed"
    assert "diffusive regime" in result["quality"]["statistical_adequacy_reason"]


def _recoiling_framework_dataset(*, seed: int = 11, n_frames: int = 1200):
    """Li random walk plus a rigid framework that keeps the total momentum zero."""

    rng = np.random.default_rng(seed)
    symbols = ["Li"] * 24 + ["P"] * 4 + ["S"] * 20 + ["Cl"] * 4
    masses = Atoms(symbols).get_masses()
    n_mobile = 24
    steps = np.zeros((n_frames, len(symbols), 3))
    steps[1:, :n_mobile] = rng.normal(scale=0.1, size=(n_frames - 1, n_mobile, 3))
    momentum = np.einsum("fad,a->fd", steps[:, :n_mobile], masses[:n_mobile])
    steps[:, n_mobile:] = -(momentum / masses[n_mobile:].sum())[:, None]
    start = rng.uniform(0.0, 20.0, size=(len(symbols), 3))
    positions = start + np.cumsum(steps, axis=0)
    frames = [
        Atoms(symbols, positions=frame, cell=[20.0] * 3, pbc=True)
        for frame in positions
    ]
    dataset = TrajectoryDataset.from_frames(
        frames,
        times_fs=np.arange(n_frames, dtype=float) * 100.0,
        positions_convention="unwrapped",
    )
    ratio = (masses[n_mobile:].sum() / masses.sum()) ** 2
    return dataset, float(ratio)


def test_collective_conductivity_warns_without_the_framework_frame() -> None:
    dataset, expected_ratio = _recoiling_framework_dataset()

    def run(reference: str) -> dict:
        return kinisi_transport(
            dataset,
            mobile_species="Li",
            ionic_charge_e=1,
            fit_start_ps=1.0,
            lag_step_ps=1.0,
            lag_stop_ps=20.0,
            temperature_K=600.0,
            collective_conductivity=True,
            drift_reference=reference,
            random_seed=4,
            n_samples=200,
            n_walkers=16,
            n_burn=100,
            n_thin=1,
        )

    uncorrected, corrected = run("none"), run("nonmobile")
    measured = uncorrected["D_sigma"]["mean"] / corrected["D_sigma"]["mean"]
    # The size of the bias the warning announces is the size that is measured.
    assert measured == pytest.approx(expected_ratio, rel=0.05)
    text = " ".join(uncorrected["warnings"])
    assert f"{expected_ratio:.3f}" in text
    assert "--drift-reference nonmobile" in text
    assert "framework-drift correction" not in " ".join(corrected.get("warnings", []))


def _hopping_dataset(tmp_path):
    """Li hopping on a simple cubic site lattice inside a static framework."""

    from pymatgen.core import Lattice, Structure

    rng = np.random.default_rng(3)
    spacing, size, n_frames, n_mobile, n_framework = 3.0, 3, 1500, 12, 30
    sites = np.array(list(np.ndindex(size, size, size)))
    hops = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    )

    def index(site):
        x, y, z = np.mod(site, size)
        return int(x * size * size + y * size + z)

    start = rng.permutation(len(sites))[:n_mobile]
    unwrapped = sites[start].astype(int)
    occupied = {int(site): atom for atom, site in enumerate(start)}
    framework = rng.uniform(0.0, spacing * size, size=(n_framework, 3))
    trajectory = np.empty((n_frames, n_mobile + n_framework, 3))
    n_jumps = 0
    for frame in range(n_frames):
        if frame:
            for atom in range(n_mobile):
                if rng.random() > 0.01:
                    continue
                target = unwrapped[atom] + hops[rng.integers(6)]
                if index(target) not in occupied:
                    del occupied[index(unwrapped[atom])]
                    occupied[index(target)] = atom
                    unwrapped[atom] = target
                    n_jumps += 1
        trajectory[frame, :n_mobile] = (unwrapped + 0.5) * spacing + rng.normal(
            scale=0.12, size=(n_mobile, 3)
        )
        trajectory[frame, n_mobile:] = framework
    cell = np.eye(3) * spacing * size
    site_file = tmp_path / "sites.cif"
    Structure(
        Lattice(cell),
        ["Li"] * len(sites),
        (sites + 0.5) * spacing,
        coords_are_cartesian=True,
    ).to(filename=str(site_file))
    symbols = ["Li"] * n_mobile + ["S"] * n_framework
    dataset = TrajectoryDataset.from_frames(
        [Atoms(symbols, positions=x, cell=cell, pbc=True) for x in trajectory],
        times_fs=np.arange(n_frames, dtype=float) * 50.0,
        positions_convention="unwrapped",
    )
    return dataset, site_file, n_mobile, n_jumps


def test_gemdat_crosscheck_describes_the_mobile_ions(tmp_path) -> None:
    """Framework atoms must not enter the diffusivity or the Haven ratio."""

    dataset, site_file, n_mobile, n_jumps = _hopping_dataset(tmp_path)
    result = gemdat_electrolyte(
        dataset,
        mobile_species="Li",
        sites_path=site_file,
        temperature_K=600.0,
        drift_reference="nonmobile",
    )
    assert result.summary["number_of_jumps"] == n_jumps

    # GEMDAT's own convention: end-point displacement over the total time.
    displacement = (dataset.positions[-1] - dataset.positions[0])[:n_mobile] * 1e-10
    six_t = 6.0 * dataset.nframes * dataset.frame_interval_fs * 1e-15
    tracer = np.mean(np.sum(displacement**2, axis=1)) / six_t
    collective = np.sum(np.sum(displacement, axis=0) ** 2) / n_mobile / six_t
    crosscheck = result.summary["diagnostic_crosscheck"]
    assert crosscheck["mobile_species"] == "Li"
    assert crosscheck["tracer_diffusivity"] == pytest.approx(tracer, rel=1e-3)
    assert crosscheck["collective_diffusivity"] == pytest.approx(collective, rel=1e-3)
    assert crosscheck["haven_ratio"] == pytest.approx(tracer / collective, rel=1e-3)


def test_jump_rate_csv_names_the_site_pair(tmp_path) -> None:
    from mliport.analysis.runner import _dispatch
    from mliport.analysis.schema import AnalysisRequest

    pytest.importorskip("matplotlib")
    dataset, site_file, n_mobile, n_jumps = _hopping_dataset(tmp_path)
    result = gemdat_electrolyte(
        dataset,
        mobile_species="Li",
        sites_path=site_file,
        temperature_K=600.0,
        drift_reference="nonmobile",
    )
    rates = result.tables["jump_rates"]
    assert list(rates.columns[:2]) == ["start_site", "destination_site"]
    total_time_s = dataset.nframes * dataset.frame_interval_fs * 1e-15
    assert rates["jump_rate_s^-1"].sum() == pytest.approx(
        n_jumps / n_mobile / total_time_s, rel=1e-6
    )

    # The file on disk is what a reader gets, so check it as well.
    from unittest import mock

    output = tmp_path / "out"
    output.mkdir()
    with (
        mock.patch("mliport.analysis.runner._load_dataset", return_value=dataset),
        mock.patch(
            "mliport.analysis.electrolyte.gemdat_electrolyte", return_value=result
        ),
    ):
        _dispatch(AnalysisRequest("electrolyte", "run", {}), output)
    header = (output / "jump_rates.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("start_site,destination_site,")

"""`confsearch run` CLI flags must reach the resolved run options.

Regression for a silent-parameter bug: ``--temperature-high``,
``--temperature-low``, ``--hold-ps``, ``--cool-ps``,
``--snapshot-interval-ps`` and ``--export-window`` were declared without a
``cs_`` argparse destination, while ``_build_cli_opts`` reads ``args.cs_*``.
The flags parsed successfully and were then dropped, so the run used the
built-in defaults with no warning (and the TUI, which emits
``--temperature-high``, lost its temperature field the same way).

The test is resolution-only: it does not load a model or run dynamics.
"""

from __future__ import annotations

from pathlib import Path

from ase import Atoms
from ase.io import write as ase_write

from mliport.cli import _resolve_engine_config, create_parser


def _inputs(tmp_path: Path) -> list[str]:
    slab = Atoms(
        "Cu4",
        positions=[
            [0.0, 0.0, 0.0],
            [1.8, 1.8, 0.0],
            [3.6, 0.0, 0.0],
            [0.0, 3.6, 0.0],
        ],
        cell=[7.2, 7.2, 30.0],
        pbc=(True, True, False),
    )
    slab_path = tmp_path / "slab.vasp"
    ase_write(slab_path, slab, format="vasp")
    molecule = Atoms(
        "CH4",
        positions=[
            [0.0, 0.0, 0.0],
            [1.09, 0.0, 0.0],
            [-0.36, 1.03, 0.0],
            [-0.36, -0.51, 0.89],
            [-0.36, -0.51, -0.89],
        ],
        cell=[10.0, 10.0, 10.0],
        pbc=False,
    )
    molecule_path = tmp_path / "molecule.xyz"
    ase_write(molecule_path, molecule, format="xyz")
    model = tmp_path / "model.pt"
    model.write_bytes(b"confsearch-cli-options")
    return [
        "confsearch",
        "run",
        "--slab",
        str(slab_path),
        "--molecule",
        str(molecule_path),
        "--n-starts",
        "4",
        "--model",
        str(model),
        "--model-type",
        "mace",
        "--task",
        "bulk",
        "--device",
        "cpu",
        "--output",
        str(tmp_path / "out"),
    ]


def test_confsearch_run_scalar_flags_reach_run_options(tmp_path: Path) -> None:
    argv = [
        *_inputs(tmp_path),
        "--temperature-high",
        "450",
        "--temperature-low",
        "280",
        "--hold-ps",
        "0.7",
        "--cool-ps",
        "0.6",
        "--snapshot-interval-ps",
        "0.3",
        "--export-window",
        "0.3",
    ]
    args = create_parser().parse_args(argv)
    _engine, resolved, _settings = _resolve_engine_config(args, "confsearch")

    expected = {
        "cs_temperature_high": 450.0,
        "cs_temperature_low": 280.0,
        "cs_hold_ps": 0.7,
        "cs_cool_ps": 0.6,
        "cs_snapshot_interval_ps": 0.3,
        "cs_export_window": 0.3,
    }
    for key, value in expected.items():
        assert resolved.run_options[key] == value
        assert resolved.sources[key].source == "CLI"


def test_confsearch_run_defaults_when_flags_absent(tmp_path: Path) -> None:
    args = create_parser().parse_args(_inputs(tmp_path))
    _engine, resolved, _settings = _resolve_engine_config(args, "confsearch")

    assert resolved.run_options["cs_temperature_high"] == 500.0
    assert resolved.run_options["cs_hold_ps"] == 2.0
    assert resolved.run_options["cs_snapshot_interval_ps"] == 0.5
    assert resolved.sources["cs_hold_ps"].source != "CLI"

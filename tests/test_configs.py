from __future__ import annotations

import sys
from pathlib import Path

from dipoles2d.config import load_yaml, system_from_config, trial_from_config


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.render_config_grid import _expand_jobs  # noqa: E402


def test_quick_configs_build_trials() -> None:
    for path in (ROOT / "configs" / "quick").glob("*.yaml"):
        config = load_yaml(path)
        box, _, n_particles = system_from_config(config)
        trial = trial_from_config(config)
        assert n_particles > 0
        assert box.area > 0.0
        assert trial.box.area == box.area


def test_production_fig1_grid_expands_expected_count() -> None:
    grid = load_yaml(ROOT / "configs" / "production" / "fig1_energy_grid.yaml")
    jobs = _expand_jobs(grid)
    assert len(jobs) == 11 * (4 + 4)
    assert all(job["dmc"]["time_step"] > 0.0 for job in jobs)


def test_production_fig4_grid_expands_expected_count() -> None:
    grid = load_yaml(ROOT / "configs" / "production" / "fig4_obdm_grid.yaml")
    jobs = _expand_jobs(grid)
    assert len(jobs) == 7 * 3
    assert all(job["phase"] == "gas" for job in jobs)

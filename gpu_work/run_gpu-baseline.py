"""Run one DMC config on the GPU and write the standard result JSON.

Output is byte-compatible with ``dipoles2d run`` (via ``dmc_result_record``) so
the existing ``dipoles2d analyze`` postprocessing works unchanged.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from dipoles2d.cli import _settings
from dipoles2d.config import load_yaml, system_from_config, trial_from_config
from dipoles2d.dmc import DMCSettings
from dipoles2d.dmc_gpu import run_dmc_gpu
from dipoles2d.results import dmc_result_record, write_json


def main() -> int:
    parser = argparse.ArgumentParser(prog="run_gpu")
    parser.add_argument("config")
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk", type=int, default=None,
                        help="walkers processed per GPU batch (default: auto)")
    parser.add_argument("--progress-every", type=int, default=0)
    args = parser.parse_args()

    config = load_yaml(args.config)
    name = str(config.get("name", Path(args.config).stem))
    box, lattice, n_particles = system_from_config(config)
    trial = trial_from_config(config)
    settings = _settings(DMCSettings, config.get("dmc", {}))

    t0 = time.time()
    result = run_dmc_gpu(
        trial,
        density=float(config["density"]),
        phase=str(config["phase"]),
        n_particles=n_particles,
        settings=settings,
        sites=lattice.sites if lattice is not None else None,
        chunk=args.chunk,
        progress_every=args.progress_every,
    )
    elapsed = time.time() - t0

    record = dmc_result_record(result, name=name, config_path=str(args.config))
    record["wall_seconds"] = elapsed
    record["backend"] = "gpu"
    write_json(args.output, record)
    print(
        f"{name}: E/N={record['energy_raw']:.8g} +/- {record['energy_stderr']:.2g}, "
        f"tail-corrected={record['energy_tail_corrected']:.8g}  "
        f"[{elapsed:.1f}s, {record['n_blocks']} blocks, ess_min={record['ess_min']:.0f}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

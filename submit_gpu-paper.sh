#!/usr/bin/env bash
# Submit the CONVERGED -paper run: forward-walking pure-g2 branching DMC + dt->0
# extrapolation + more statistics/sizes.  Main DMC on one H200; postprocessing on
# rtx (per request).  (The earlier, unstable extrapolated-g2 run is saved as
# submit_gpu-paper-unstable.sh / results/gpu_paper-unstable.)
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
ACCOUNT="${ACCOUNT:-pi_lg358}"
PARTITION="${PARTITION:-gpu_h200}"
GPU_SPEC="${GPU_SPEC:-h200:1}"
NWORKERS="${NWORKERS:-1}"
JOB_TIME="${JOB_TIME:-24:00:00}"
JOB_MEM="${JOB_MEM:-64G}"
CPUS="${CPUS:-6}"
PP_PARTITION="${PP_PARTITION:-gpu_devel}"
PP_GPU="${PP_GPU:-rtx_5000_ada:1}"
BOOTSTRAP="${BOOTSTRAP:-5000}"
PYMOD="${PYMOD:-Python/3.12.3-GCCcore-13.3.0}"

cd "$PROJECT_DIR"
mkdir -p logs logs/paper runs configs/gpu_paper results/gpu_paper results/analysis_gpu-paper
module load "$PYMOD" 2>/dev/null || true

PYTHONPATH=src ./.venv/bin/python gpu_work/make_grid-paper.py \
  --config-dir configs/gpu_paper --results-dir results/gpu_paper \
  --manifest runs/gpu_paper_manifest.txt
NJOBS="$(wc -l < runs/gpu_paper_manifest.txt | tr -d ' ')"
echo "converged -paper: $NJOBS configs; $NWORKERS H200 worker(s); postprocess on $PP_GPU."
export PROJECT_DIR PYMOD BOOTSTRAP

array_job="$(
  sbatch --parsable --account="$ACCOUNT" --job-name=dip_paper_w --partition="$PARTITION" \
    --gpus="$GPU_SPEC" --time="$JOB_TIME" --cpus-per-task="$CPUS" --mem="$JOB_MEM" \
    --array="1-${NWORKERS}" --output="logs/paper/w_%A_%a.out" --error="logs/paper/w_%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"; module load "$PYMOD" 2>/dev/null || true
W="${SLURM_ARRAY_TASK_ID}"; LOCKDIR="results/gpu_paper/.locks/${SLURM_ARRAY_JOB_ID}"; mkdir -p "$LOCKDIR"
echo "[$(date)] converged paper worker ${W} on $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader || true
while read -r name; do
  [ -z "$name" ] && continue
  out="results/gpu_paper/${name}.json"; [ -s "$out" ] && continue
  mkdir "$LOCKDIR/${name}" 2>/dev/null || continue
  echo "[$(date)] paper -> ${name}"
  PYTHONPATH=src ./.venv/bin/python gpu_work/run_gpu-paper.py \
    "configs/gpu_paper/${name}.yaml" --output "$out" --progress-every 10000 \
    || echo "[$(date)] FAILED ${name}"
done < runs/gpu_paper_manifest.txt
echo "[$(date)] converged paper worker ${W} done"
SBATCH
)"
echo "Submitted converged paper worker array: $array_job"

analysis_job="$(
  sbatch --parsable --account="$ACCOUNT" --job-name=dip_paper_an --partition="$PP_PARTITION" \
    --gpus="$PP_GPU" --dependency="afterany:${array_job}" --time="00:30:00" --cpus-per-task=4 --mem="16G" \
    --output="logs/paper/analysis_%j.out" --error="logs/paper/analysis_%j.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"; module load "$PYMOD" 2>/dev/null || true
echo "[$(date)] paper analysis ($(ls results/gpu_paper/*.json 2>/dev/null | wc -l) JSONs)"
PYTHONPATH=src ./.venv/bin/python -m dipoles2d.cli analyze results/gpu_paper \
  --output-dir results/analysis_gpu-paper --bootstrap "$BOOTSTRAP" || echo "analyze failed"
PYTHONPATH=src ./.venv/bin/python scripts/plot_fig1.py results/gpu_paper \
  --output results/analysis_gpu-paper/fig1_energy-paper.png --with-fit || echo "plot failed"
[ -f results/analysis_gpu-paper/transition.json ] && cp results/analysis_gpu-paper/transition.json results/analysis_gpu-paper/transition-paper.json
echo "=== transition (converged paper) ==="; cat results/analysis_gpu-paper/transition.json || true
SBATCH
)"
echo "Submitted converged paper analysis on rtx (afterany:${array_job}): $analysis_job"
echo "Watch: squeue -u $USER | grep dip_paper"

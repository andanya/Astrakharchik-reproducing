#!/usr/bin/env bash
# Submit the GPU DMC equation-of-state grid for the Astrakharchik 2D-dipole
# superfluid->crystal transition using long-lived GPU "workers".
#
# Design for scarce H200s: instead of one Slurm allocation per config (which
# releases the GPU after every short job and rejoins the queue), we launch
# NWORKERS long-lived jobs.  Each holds ONE H200 for its whole lifetime and
# pulls configs from a shared atomic-lock work queue until none remain.  If only
# one H200 is ever granted, that single worker processes all configs itself.
# Restart-safe: finished configs (non-empty JSON) are skipped, and the lock dir
# is keyed by array-job id so a fresh submission re-runs only what is missing.
#
# Targets H200 (cupy-cuda12x JITs on Hopper/Ada, not Blackwell).
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
ACCOUNT="${ACCOUNT:-pi_lg358}"
PARTITION="${PARTITION:-gpu_h200}"
GPU_SPEC="${GPU_SPEC:-h200:1}"
NWORKERS="${NWORKERS:-2}"
JOB_TIME="${JOB_TIME:-20:00:00}"
JOB_MEM="${JOB_MEM:-48G}"
CPUS="${CPUS:-6}"
ANALYSIS_PARTITION="${ANALYSIS_PARTITION:-day}"
BOOTSTRAP="${BOOTSTRAP:-5000}"
PYMOD="${PYMOD:-Python/3.12.3-GCCcore-13.3.0}"

cd "$PROJECT_DIR"
mkdir -p logs runs configs/gpu_prod results/gpu_prod results/analysis_gpu

module load "$PYMOD" 2>/dev/null || true

# 1. Render the per-job configs and manifest.
PYTHONPATH=src ./.venv/bin/python gpu_work/make_grid-baseline.py \
  --config-dir configs/gpu_prod \
  --results-dir results/gpu_prod \
  --manifest runs/gpu_prod_manifest.txt

NJOBS="$(wc -l < runs/gpu_prod_manifest.txt | tr -d ' ')"
echo "Manifest has $NJOBS configs; launching $NWORKERS H200 worker(s)."

export PROJECT_DIR PYMOD BOOTSTRAP

# 2. Worker array: NWORKERS tasks, each holds one H200 and drains the queue.
array_job="$(
  sbatch --parsable \
    --account="$ACCOUNT" \
    --job-name=dip_gpu_w \
    --partition="$PARTITION" \
    --gpus="$GPU_SPEC" \
    --time="$JOB_TIME" \
    --cpus-per-task="$CPUS" \
    --mem="$JOB_MEM" \
    --array="1-${NWORKERS}" \
    --output="logs/gpuw_%A_%a.out" \
    --error="logs/gpuw_%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"
module load "$PYMOD" 2>/dev/null || true
W="${SLURM_ARRAY_TASK_ID}"
LOCKDIR="results/gpu_prod/.locks/${SLURM_ARRAY_JOB_ID}"
mkdir -p "$LOCKDIR"
echo "[$(date)] worker ${W} on $(hostname)"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || true

processed=0
while read -r name; do
  [ -z "$name" ] && continue
  out="results/gpu_prod/${name}.json"
  [ -s "$out" ] && continue                          # already done
  mkdir "$LOCKDIR/${name}" 2>/dev/null || continue   # claim; another worker has it
  echo "[$(date)] worker ${W} -> ${name}"
  if PYTHONPATH=src ./.venv/bin/python gpu_work/run_gpu-baseline.py \
       "configs/gpu_prod/${name}.yaml" --output "$out" --progress-every 8000; then
    processed=$((processed+1))
  else
    echo "[$(date)] worker ${W} FAILED ${name}"
  fi
done < runs/gpu_prod_manifest.txt

echo "[$(date)] worker ${W} finished; processed ${processed} config(s)"
SBATCH
)"
echo "Submitted worker array: $array_job (1-${NWORKERS})"

# 3. Dependent analysis (CPU only): finite-size extrapolation + transition
#    crossing + Fig.1 plot.  Runs once all workers exit (afterany).
analysis_job="$(
  sbatch --parsable \
    --account="$ACCOUNT" \
    --job-name=dip_gpu_analysis \
    --partition="$ANALYSIS_PARTITION" \
    --dependency="afterany:${array_job}" \
    --time="01:00:00" \
    --cpus-per-task=4 \
    --mem="16G" \
    --output="logs/gpu_analysis_%j.out" \
    --error="logs/gpu_analysis_%j.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"
module load "$PYMOD" 2>/dev/null || true
echo "[$(date)] analysis over results/gpu_prod ($(ls results/gpu_prod/*.json 2>/dev/null | wc -l) JSONs)"
PYTHONPATH=src ./.venv/bin/python -m dipoles2d.cli analyze results/gpu_prod \
  --output-dir results/analysis_gpu \
  --bootstrap "$BOOTSTRAP" || echo "analyze failed (maybe too few points)"
PYTHONPATH=src ./.venv/bin/python scripts/plot_fig1.py results/gpu_prod \
  --output results/analysis_gpu/fig1_energy.png --with-fit || echo "plot failed"
echo "=== transition.json ==="
cat results/analysis_gpu/transition.json || true
SBATCH
)"
echo "Submitted analysis (afterany:${array_job}): $analysis_job"
echo
echo "Watch:   squeue -u $USER | grep dip_gpu"
echo "Results: results/gpu_prod/*.json  ->  results/analysis_gpu/transition.json"

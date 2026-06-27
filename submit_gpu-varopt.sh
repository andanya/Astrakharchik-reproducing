#!/usr/bin/env bash
# Submit the VARIATIONALLY-OPTIMIZED GPU DMC grid (-varopt): each config first
# optimizes the trial wavefunction by minimizing the VMC energy (Rmatch for the
# gas; Rmatch + Nosanow alpha for the crystal), then runs DMC with the optimized
# trial.  Same long-lived H200 worker-queue model as the baseline.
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
mkdir -p logs logs/varopt runs configs/gpu_varopt results/gpu_varopt results/analysis_gpu-varopt

module load "$PYMOD" 2>/dev/null || true

# 1. Render the -varopt configs and manifest.
PYTHONPATH=src ./.venv/bin/python gpu_work/make_grid-varopt.py \
  --config-dir configs/gpu_varopt \
  --results-dir results/gpu_varopt \
  --manifest runs/gpu_varopt_manifest.txt

NJOBS="$(wc -l < runs/gpu_varopt_manifest.txt | tr -d ' ')"
echo "Manifest has $NJOBS configs; launching $NWORKERS H200 worker(s)."

export PROJECT_DIR PYMOD BOOTSTRAP

# 2. Worker array: each holds one H200 and drains the shared queue.
array_job="$(
  sbatch --parsable \
    --account="$ACCOUNT" \
    --job-name=dip_vo_w \
    --partition="$PARTITION" \
    --gpus="$GPU_SPEC" \
    --time="$JOB_TIME" \
    --cpus-per-task="$CPUS" \
    --mem="$JOB_MEM" \
    --array="1-${NWORKERS}" \
    --output="logs/varopt/vow_%A_%a.out" \
    --error="logs/varopt/vow_%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"
module load "$PYMOD" 2>/dev/null || true
W="${SLURM_ARRAY_TASK_ID}"
LOCKDIR="results/gpu_varopt/.locks/${SLURM_ARRAY_JOB_ID}"
mkdir -p "$LOCKDIR"
echo "[$(date)] varopt worker ${W} on $(hostname)"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || true

processed=0
while read -r name; do
  [ -z "$name" ] && continue
  out="results/gpu_varopt/${name}.json"
  [ -s "$out" ] && continue                          # already done
  mkdir "$LOCKDIR/${name}" 2>/dev/null || continue   # claim
  echo "[$(date)] varopt worker ${W} -> ${name}"
  if PYTHONPATH=src ./.venv/bin/python gpu_work/run_gpu-varopt.py \
       "configs/gpu_varopt/${name}.yaml" --output "$out" --progress-every 8000; then
    processed=$((processed+1))
  else
    echo "[$(date)] varopt worker ${W} FAILED ${name}"
  fi
done < runs/gpu_varopt_manifest.txt

echo "[$(date)] varopt worker ${W} finished; processed ${processed} config(s)"
SBATCH
)"
echo "Submitted varopt worker array: $array_job (1-${NWORKERS})"

# 3. Dependent analysis (CPU only): finite-size extrapolation + transition + plot.
analysis_job="$(
  sbatch --parsable \
    --account="$ACCOUNT" \
    --job-name=dip_vo_analysis \
    --partition="$ANALYSIS_PARTITION" \
    --dependency="afterany:${array_job}" \
    --time="01:00:00" \
    --cpus-per-task=4 \
    --mem="16G" \
    --output="logs/varopt/analysis_%j.out" \
    --error="logs/varopt/analysis_%j.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"
module load "$PYMOD" 2>/dev/null || true
echo "[$(date)] varopt analysis over results/gpu_varopt ($(ls results/gpu_varopt/*.json 2>/dev/null | wc -l) JSONs)"
PYTHONPATH=src ./.venv/bin/python -m dipoles2d.cli analyze results/gpu_varopt \
  --output-dir results/analysis_gpu-varopt \
  --bootstrap "$BOOTSTRAP" || echo "analyze failed (maybe too few points)"
PYTHONPATH=src ./.venv/bin/python scripts/plot_fig1.py results/gpu_varopt \
  --output results/analysis_gpu-varopt/fig1_energy-varopt.png --with-fit || echo "plot failed"
# tag the transition file
if [ -f results/analysis_gpu-varopt/transition.json ]; then
  cp results/analysis_gpu-varopt/transition.json results/analysis_gpu-varopt/transition-varopt.json
fi
echo "=== transition (varopt) ==="
cat results/analysis_gpu-varopt/transition.json || true
SBATCH
)"
echo "Submitted analysis (afterany:${array_job}): $analysis_job"
echo
echo "Watch:   squeue -u $USER | grep dip_vo"
echo "Results: results/gpu_varopt/*.json  ->  results/analysis_gpu-varopt/transition-varopt.json"

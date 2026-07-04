#!/usr/bin/env bash
# Submit the paper-faithful GPU DMC grid using the STANDARD branching DMC +
# measured-g2(r) tail backend.  Two variants via VARIANT env var:
#   VARIANT=paper            (default) near-square triangular solid cells
#   VARIANT=paper-distorted            anisotropic nx=ny solid cells (control)
# Same long-lived H200 worker-queue model + dependent analysis.
set -euo pipefail

VARIANT="${VARIANT:-paper}"
case "$VARIANT" in
  paper)            DISTORTED="" ;;
  paper-distorted)  DISTORTED="--distorted" ;;
  *) echo "VARIANT must be paper or paper-distorted"; exit 1 ;;
esac
TAG="$VARIANT"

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
mkdir -p logs "logs/${TAG}" runs "configs/gpu_${TAG}" "results/gpu_${TAG}" "results/analysis_gpu-${TAG}"
module load "$PYMOD" 2>/dev/null || true

PYTHONPATH=src ./.venv/bin/python gpu_work/make_grid-paper-unstable.py $DISTORTED \
  --config-dir "configs/gpu_${TAG}" \
  --results-dir "results/gpu_${TAG}" \
  --manifest "runs/gpu_${TAG}_manifest.txt"

NJOBS="$(wc -l < runs/gpu_${TAG}_manifest.txt | tr -d ' ')"
echo "VARIANT=$VARIANT: manifest has $NJOBS configs; launching $NWORKERS H200 worker(s)."
export PROJECT_DIR PYMOD BOOTSTRAP TAG

array_job="$(
  sbatch --parsable \
    --account="$ACCOUNT" --job-name="dip_${TAG}_w" --partition="$PARTITION" \
    --gpus="$GPU_SPEC" --time="$JOB_TIME" --cpus-per-task="$CPUS" --mem="$JOB_MEM" \
    --array="1-${NWORKERS}" \
    --output="logs/${TAG}/w_%A_%a.out" --error="logs/${TAG}/w_%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"
module load "$PYMOD" 2>/dev/null || true
W="${SLURM_ARRAY_TASK_ID}"
LOCKDIR="results/gpu_${TAG}/.locks/${SLURM_ARRAY_JOB_ID}"
mkdir -p "$LOCKDIR"
echo "[$(date)] ${TAG} worker ${W} on $(hostname)"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || true
processed=0
while read -r name; do
  [ -z "$name" ] && continue
  out="results/gpu_${TAG}/${name}.json"
  [ -s "$out" ] && continue
  mkdir "$LOCKDIR/${name}" 2>/dev/null || continue
  echo "[$(date)] ${TAG} worker ${W} -> ${name}"
  if PYTHONPATH=src ./.venv/bin/python gpu_work/run_gpu-paper-unstable.py \
       "configs/gpu_${TAG}/${name}.yaml" --output "$out" --progress-every 8000; then
    processed=$((processed+1))
  else
    echo "[$(date)] ${TAG} worker ${W} FAILED ${name}"
  fi
done < "runs/gpu_${TAG}_manifest.txt"
echo "[$(date)] ${TAG} worker ${W} finished; processed ${processed}"
SBATCH
)"
echo "Submitted ${TAG} worker array: $array_job (1-${NWORKERS})"

analysis_job="$(
  sbatch --parsable \
    --account="$ACCOUNT" --job-name="dip_${TAG}_an" --partition="$ANALYSIS_PARTITION" \
    --dependency="afterany:${array_job}" --time="01:00:00" --cpus-per-task=4 --mem="16G" \
    --output="logs/${TAG}/analysis_%j.out" --error="logs/${TAG}/analysis_%j.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"
module load "$PYMOD" 2>/dev/null || true
echo "[$(date)] ${TAG} analysis over results/gpu_${TAG} ($(ls results/gpu_${TAG}/*.json 2>/dev/null | wc -l) JSONs)"
PYTHONPATH=src ./.venv/bin/python -m dipoles2d.cli analyze "results/gpu_${TAG}" \
  --output-dir "results/analysis_gpu-${TAG}" --bootstrap "$BOOTSTRAP" || echo "analyze failed"
PYTHONPATH=src ./.venv/bin/python scripts/plot_fig1.py "results/gpu_${TAG}" \
  --output "results/analysis_gpu-${TAG}/fig1_energy-${TAG}.png" --with-fit || echo "plot failed"
if [ -f "results/analysis_gpu-${TAG}/transition.json" ]; then
  cp "results/analysis_gpu-${TAG}/transition.json" "results/analysis_gpu-${TAG}/transition-${TAG}.json"
fi
echo "=== transition (${TAG}) ==="
cat "results/analysis_gpu-${TAG}/transition.json" || true
SBATCH
)"
echo "Submitted ${TAG} analysis (afterany:${array_job}): $analysis_job"
echo "Watch:   squeue -u $USER | grep dip_${TAG}"

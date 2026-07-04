#!/usr/bin/env bash
# Submit -ewald-distorted: exact Ewald 1/r^3 DMC on DISTORTED (nx=ny) solid cells,
# to confirm Ewald is cell-shape robust.  Reuses the shape-agnostic runner
# (run_gpu-ewald.py) and PRE-SEEDS the gas branch from the finished -ewald run
# (identical square-cell gas), so the worker computes only the distorted solids.
# Main DMC on one H200; analysis on the CPU `day` partition (gpu_devel cancels
# dependent jobs, and the analysis needs no GPU).
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
ACCOUNT="${ACCOUNT:-pi_lg358}"
PARTITION="${PARTITION:-gpu_h200}"
GPU_SPEC="${GPU_SPEC:-h200:1}"
NWORKERS="${NWORKERS:-1}"
JOB_TIME="${JOB_TIME:-12:00:00}"
JOB_MEM="${JOB_MEM:-48G}"
CPUS="${CPUS:-6}"
PP_PARTITION="${PP_PARTITION:-day}"
BOOTSTRAP="${BOOTSTRAP:-5000}"
PYMOD="${PYMOD:-Python/3.12.3-GCCcore-13.3.0}"

cd "$PROJECT_DIR"
mkdir -p logs logs/ewald-distorted runs configs/gpu_ewald-distorted \
         results/gpu_ewald-distorted results/analysis_gpu-ewald-distorted
module load "$PYMOD" 2>/dev/null || true

PYTHONPATH=src ./.venv/bin/python gpu_work/make_grid-ewald-distorted.py \
  --config-dir configs/gpu_ewald-distorted --results-dir results/gpu_ewald-distorted \
  --manifest runs/gpu_ewald-distorted_manifest.txt

# Reuse the identical gas branch from the finished -ewald run (square gas cell).
seeded=0
for f in results/gpu_ewald/gas_*.json; do
  [ -s "$f" ] || continue
  cp -n "$f" "results/gpu_ewald-distorted/$(basename "$f")" && seeded=$((seeded+1))
done
echo "Pre-seeded $seeded gas results from -ewald (worker will compute only distorted solids)."
NJOBS="$(wc -l < runs/gpu_ewald-distorted_manifest.txt | tr -d ' ')"
echo "ewald-distorted: $NJOBS configs total; $NWORKERS H200 worker(s)."
export PROJECT_DIR PYMOD BOOTSTRAP

array_job="$(
  sbatch --parsable --account="$ACCOUNT" --job-name=dip_ewd_w --partition="$PARTITION" \
    --gpus="$GPU_SPEC" --time="$JOB_TIME" --cpus-per-task="$CPUS" --mem="$JOB_MEM" \
    --array="1-${NWORKERS}" --output="logs/ewald-distorted/w_%A_%a.out" --error="logs/ewald-distorted/w_%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"; module load "$PYMOD" 2>/dev/null || true
W="${SLURM_ARRAY_TASK_ID}"; LOCKDIR="results/gpu_ewald-distorted/.locks/${SLURM_ARRAY_JOB_ID}"; mkdir -p "$LOCKDIR"
echo "[$(date)] ewald-distorted worker ${W} on $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader || true
while read -r name; do
  [ -z "$name" ] && continue
  out="results/gpu_ewald-distorted/${name}.json"; [ -s "$out" ] && continue
  mkdir "$LOCKDIR/${name}" 2>/dev/null || continue
  echo "[$(date)] ewald-distorted -> ${name}"
  PYTHONPATH=src ./.venv/bin/python gpu_work/run_gpu-ewald.py \
    "configs/gpu_ewald-distorted/${name}.yaml" --output "$out" --progress-every 8000 \
    || echo "[$(date)] FAILED ${name}"
done < runs/gpu_ewald-distorted_manifest.txt
echo "[$(date)] ewald-distorted worker ${W} done"
SBATCH
)"
echo "Submitted ewald-distorted worker array: $array_job"

analysis_job="$(
  sbatch --parsable --account="$ACCOUNT" --job-name=dip_ewd_an --partition="$PP_PARTITION" \
    --dependency="afterany:${array_job}" --time="00:30:00" --cpus-per-task=4 --mem="16G" \
    --output="logs/ewald-distorted/analysis_%j.out" --error="logs/ewald-distorted/analysis_%j.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"; module load "$PYMOD" 2>/dev/null || true
echo "[$(date)] ewald-distorted analysis ($(ls results/gpu_ewald-distorted/*.json 2>/dev/null | wc -l) JSONs)"
PYTHONPATH=src ./.venv/bin/python -m dipoles2d.cli analyze results/gpu_ewald-distorted \
  --output-dir results/analysis_gpu-ewald-distorted --bootstrap "$BOOTSTRAP" || echo "analyze failed"
echo "=== transition (ewald-distorted) ==="; cat results/analysis_gpu-ewald-distorted/transition.json || true
SBATCH
)"
echo "Submitted ewald-distorted analysis on $PP_PARTITION (afterany:${array_job}): $analysis_job"
echo "Watch: squeue -u $USER | grep dip_ewd"

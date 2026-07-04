#!/usr/bin/env bash
# Resume the converged -paper run: a fresh H200 worker that re-reads the existing
# manifest and skips already-finished configs ([ -s out ]), computing only the
# leftovers the wall-clock-limited original job didn't reach.  Does NOT regenerate
# the grid (keeps the exact configs the finished JSONs used).
#
# DEPENDENCY: starts only AFTER the -ewald-distorted worker (and the original
# paper worker) finish, so it never competes with them for an H200.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
ACCOUNT="${ACCOUNT:-pi_lg358}"
PARTITION="${PARTITION:-gpu_h200}"
GPU_SPEC="${GPU_SPEC:-h200:1}"
NWORKERS="${NWORKERS:-1}"
JOB_TIME="${JOB_TIME:-24:00:00}"
JOB_MEM="${JOB_MEM:-64G}"
CPUS="${CPUS:-6}"
PP_PARTITION="${PP_PARTITION:-day}"
BOOTSTRAP="${BOOTSTRAP:-5000}"
PYMOD="${PYMOD:-Python/3.12.3-GCCcore-13.3.0}"
# Run only after these finish (ewald-distorted worker; original paper worker):
AFTER="${AFTER:-16815993:16718675}"

cd "$PROJECT_DIR"
module load "$PYMOD" 2>/dev/null || true
[ -s runs/gpu_paper_manifest.txt ] || { echo "missing runs/gpu_paper_manifest.txt"; exit 1; }
done_n="$(ls results/gpu_paper/*.json 2>/dev/null | wc -l | tr -d ' ')"
total_n="$(wc -l < runs/gpu_paper_manifest.txt | tr -d ' ')"
echo "paper-resume: ${done_n}/${total_n} done; resuming remainder after job(s) ${AFTER}."
export PROJECT_DIR PYMOD BOOTSTRAP

array_job="$(
  sbatch --parsable --account="$ACCOUNT" --job-name=dip_paperR_w --partition="$PARTITION" \
    --gpus="$GPU_SPEC" --time="$JOB_TIME" --cpus-per-task="$CPUS" --mem="$JOB_MEM" \
    --dependency="afterany:${AFTER}" \
    --array="1-${NWORKERS}" --output="logs/paper/resume_%A_%a.out" --error="logs/paper/resume_%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"; module load "$PYMOD" 2>/dev/null || true
W="${SLURM_ARRAY_TASK_ID}"; LOCKDIR="results/gpu_paper/.locks/${SLURM_ARRAY_JOB_ID}"; mkdir -p "$LOCKDIR"
echo "[$(date)] paper-resume worker ${W} on $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader || true
while read -r name; do
  [ -z "$name" ] && continue
  out="results/gpu_paper/${name}.json"; [ -s "$out" ] && continue
  mkdir "$LOCKDIR/${name}" 2>/dev/null || continue
  echo "[$(date)] paper-resume -> ${name}"
  PYTHONPATH=src ./.venv/bin/python gpu_work/run_gpu-paper.py \
    "configs/gpu_paper/${name}.yaml" --output "$out" --progress-every 10000 \
    || echo "[$(date)] FAILED ${name}"
done < runs/gpu_paper_manifest.txt
echo "[$(date)] paper-resume worker ${W} done"
SBATCH
)"
echo "Submitted paper-resume worker array: $array_job (afterany:${AFTER})"

analysis_job="$(
  sbatch --parsable --account="$ACCOUNT" --job-name=dip_paperR_an --partition="$PP_PARTITION" \
    --dependency="afterany:${array_job}" --time="00:30:00" --cpus-per-task=4 --mem="16G" \
    --output="logs/paper/resume_analysis_%j.out" --error="logs/paper/resume_analysis_%j.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"; module load "$PYMOD" 2>/dev/null || true
echo "[$(date)] paper analysis ($(ls results/gpu_paper/*.json 2>/dev/null | wc -l) JSONs)"
PYTHONPATH=src ./.venv/bin/python -m dipoles2d.cli analyze results/gpu_paper \
  --output-dir results/analysis_gpu-paper --bootstrap "$BOOTSTRAP" || echo "analyze failed"
echo "=== transition (converged paper) ==="; cat results/analysis_gpu-paper/transition.json || true
SBATCH
)"
echo "Submitted paper-resume analysis on $PP_PARTITION (afterany:${array_job}): $analysis_job"
echo "Watch: squeue -u $USER | grep dip_paperR"

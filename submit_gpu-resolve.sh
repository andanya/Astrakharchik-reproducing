#!/usr/bin/env bash
# Submit the -resolve run: one combined run to close the ~0.4% absolute-energy
# offset vs Astrakharchik PRL 98, 060405 (see gpu_work/make_grid-resolve.py for
# the full rationale).  Components, in manifest (priority) order:
#   A1  paper-scheme (V cut at L/2 + analytic tail) solid x=256 at the paper's
#       Fig.1-inset sizes N=30..1020 -> point-by-point overlay on their data;
#   A3  paper-scheme gas x=256 sizes;
#   B   dt x{0.5,2} and walker {2048,4096} ladders (Ewald, x=256);
#   A2  Ewald large-N (gas 400/900, solid 460/1020) at x=256 -> proper N->inf;
#   C   Ewald EoS on the paper's density grid 32..1024 (merged with the finished
#       -ewald x=200..400) -> like-for-like (a1,a2,a3) fit comparison.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
ACCOUNT="${ACCOUNT:-pi_lg358}"
PARTITION="${PARTITION:-gpu_h200}"
GPU_SPEC="${GPU_SPEC:-h200:1}"
NWORKERS="${NWORKERS:-4}"
JOB_TIME="${JOB_TIME:-24:00:00}"
JOB_MEM="${JOB_MEM:-64G}"
CPUS="${CPUS:-6}"
PP_PARTITION="${PP_PARTITION:-day}"      # CPU analysis (day partition, no GPU)
BOOTSTRAP="${BOOTSTRAP:-5000}"
PYMOD="${PYMOD:-Python/3.12.3-GCCcore-13.3.0}"

cd "$PROJECT_DIR"
mkdir -p logs/resolve runs configs/gpu_resolve \
  results/gpu_resolve-ewald results/gpu_resolve-cut results/gpu_resolve-variants \
  results/gpu_resolve-merged results/analysis_gpu-resolve
module load "$PYMOD" 2>/dev/null || true

PYTHONPATH=src ./.venv/bin/python gpu_work/make_grid-resolve.py \
  --config-dir configs/gpu_resolve --manifest runs/gpu_resolve_manifest.txt
NJOBS="$(wc -l < runs/gpu_resolve_manifest.txt | tr -d ' ')"
echo "resolve: $NJOBS configs; $NWORKERS H200 worker(s); analysis on $PP_PARTITION."
export PROJECT_DIR PYMOD BOOTSTRAP

array_job="$(
  sbatch --parsable --account="$ACCOUNT" --job-name=dip_resolve_w --partition="$PARTITION" \
    --gpus="$GPU_SPEC" --time="$JOB_TIME" --cpus-per-task="$CPUS" --mem="$JOB_MEM" \
    --array="1-${NWORKERS}" --output="logs/resolve/w_%A_%a.out" --error="logs/resolve/w_%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"; module load "$PYMOD" 2>/dev/null || true
W="${SLURM_ARRAY_TASK_ID}"; LOCKDIR="results/gpu_resolve-ewald/.locks/${SLURM_ARRAY_JOB_ID}"; mkdir -p "$LOCKDIR"
echo "[$(date)] resolve worker ${W} on $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader || true
if [ "$W" = "1" ]; then
  echo "[$(date)] running validate_cut on this GPU"
  PYTHONPATH=src ./.venv/bin/python gpu_work/validate_cut.py || echo "WARNING: validate_cut FAILED"
fi
while IFS=$'\t' read -r name subdir; do
  [ -z "$name" ] && continue
  out="results/${subdir}/${name}.json"; [ -s "$out" ] && continue
  mkdir "$LOCKDIR/${name}" 2>/dev/null || continue
  echo "[$(date)] resolve -> ${name} (${subdir})"
  PYTHONPATH=src ./.venv/bin/python gpu_work/run_gpu-resolve.py \
    "configs/gpu_resolve/${name}.yaml" --output "$out" --progress-every 8000 \
    || echo "[$(date)] FAILED ${name}"
done < runs/gpu_resolve_manifest.txt
echo "[$(date)] resolve worker ${W} done"
SBATCH
)"
echo "Submitted resolve worker array: $array_job"

analysis_job="$(
  sbatch --parsable --account="$ACCOUNT" --job-name=dip_resolve_an --partition="$PP_PARTITION" \
    --dependency="afterany:${array_job}" --time="01:00:00" --cpus-per-task=4 --mem="16G" \
    --output="logs/resolve/analysis_%j.out" --error="logs/resolve/analysis_%j.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"; module load "$PYMOD" 2>/dev/null || true
# Merge the finished -ewald run (x=200,256,320,400) with the new Ewald configs.
cp -n results/gpu_ewald/*.json results/gpu_resolve-merged/ 2>/dev/null || true
cp -n results/gpu_resolve-ewald/*.json results/gpu_resolve-merged/ 2>/dev/null || true
echo "[$(date)] resolve analysis ($(ls results/gpu_resolve-merged/*.json 2>/dev/null | wc -l) merged Ewald JSONs)"
PYTHONPATH=src ./.venv/bin/python -m dipoles2d.cli analyze results/gpu_resolve-merged \
  --output-dir results/analysis_gpu-resolve --bootstrap "$BOOTSTRAP" || echo "analyze (merged ewald) failed"
PYTHONPATH=src ./.venv/bin/python -m dipoles2d.cli analyze results/gpu_resolve-cut \
  --output-dir results/analysis_gpu-resolve-cut --bootstrap 0 || echo "analyze (cut) failed (transition fit needs >1 density; E(N) csv is the point)"
echo "=== transition (resolve, merged Ewald) ==="; cat results/analysis_gpu-resolve/transition.json || true
SBATCH
)"
echo "Submitted resolve analysis on $PP_PARTITION (afterany:${array_job}): $analysis_job"
echo "Watch: squeue -u \$USER | grep dip_resolve"

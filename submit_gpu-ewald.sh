#!/usr/bin/env bash
# Submit the -ewald run: GPU DMC with the EXACT Ewald 1/r^3 potential (no tail
# correction).  Main DMC on one H200; postprocessing on rtx (per request).
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
ACCOUNT="${ACCOUNT:-pi_lg358}"
PARTITION="${PARTITION:-gpu_h200}"
GPU_SPEC="${GPU_SPEC:-h200:1}"
NWORKERS="${NWORKERS:-1}"                 # one H200
JOB_TIME="${JOB_TIME:-20:00:00}"
JOB_MEM="${JOB_MEM:-48G}"
CPUS="${CPUS:-6}"
# Postprocessing on rtx:
PP_PARTITION="${PP_PARTITION:-gpu_devel}"
PP_GPU="${PP_GPU:-rtx_5000_ada:1}"
BOOTSTRAP="${BOOTSTRAP:-5000}"
PYMOD="${PYMOD:-Python/3.12.3-GCCcore-13.3.0}"

cd "$PROJECT_DIR"
mkdir -p logs logs/ewald runs configs/gpu_ewald results/gpu_ewald results/analysis_gpu-ewald
module load "$PYMOD" 2>/dev/null || true

PYTHONPATH=src ./.venv/bin/python gpu_work/make_grid-ewald.py \
  --config-dir configs/gpu_ewald --results-dir results/gpu_ewald \
  --manifest runs/gpu_ewald_manifest.txt
NJOBS="$(wc -l < runs/gpu_ewald_manifest.txt | tr -d ' ')"
echo "ewald: $NJOBS configs; $NWORKERS H200 worker(s); postprocess on $PP_GPU."
export PROJECT_DIR PYMOD BOOTSTRAP

array_job="$(
  sbatch --parsable --account="$ACCOUNT" --job-name=dip_ewald_w --partition="$PARTITION" \
    --gpus="$GPU_SPEC" --time="$JOB_TIME" --cpus-per-task="$CPUS" --mem="$JOB_MEM" \
    --array="1-${NWORKERS}" --output="logs/ewald/w_%A_%a.out" --error="logs/ewald/w_%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"; module load "$PYMOD" 2>/dev/null || true
W="${SLURM_ARRAY_TASK_ID}"; LOCKDIR="results/gpu_ewald/.locks/${SLURM_ARRAY_JOB_ID}"; mkdir -p "$LOCKDIR"
echo "[$(date)] ewald worker ${W} on $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader || true
while read -r name; do
  [ -z "$name" ] && continue
  out="results/gpu_ewald/${name}.json"; [ -s "$out" ] && continue
  mkdir "$LOCKDIR/${name}" 2>/dev/null || continue
  echo "[$(date)] ewald -> ${name}"
  PYTHONPATH=src ./.venv/bin/python gpu_work/run_gpu-ewald.py \
    "configs/gpu_ewald/${name}.yaml" --output "$out" --progress-every 8000 \
    || echo "[$(date)] FAILED ${name}"
done < runs/gpu_ewald_manifest.txt
echo "[$(date)] ewald worker ${W} done"
SBATCH
)"
echo "Submitted ewald worker array: $array_job"

analysis_job="$(
  sbatch --parsable --account="$ACCOUNT" --job-name=dip_ewald_an --partition="$PP_PARTITION" \
    --gpus="$PP_GPU" --dependency="afterany:${array_job}" --time="00:30:00" --cpus-per-task=4 --mem="16G" \
    --output="logs/ewald/analysis_%j.out" --error="logs/ewald/analysis_%j.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"; module load "$PYMOD" 2>/dev/null || true
echo "[$(date)] ewald analysis ($(ls results/gpu_ewald/*.json 2>/dev/null | wc -l) JSONs)"
PYTHONPATH=src ./.venv/bin/python -m dipoles2d.cli analyze results/gpu_ewald \
  --output-dir results/analysis_gpu-ewald --bootstrap "$BOOTSTRAP" || echo "analyze failed"
PYTHONPATH=src ./.venv/bin/python scripts/plot_fig1.py results/gpu_ewald \
  --output results/analysis_gpu-ewald/fig1_energy-ewald.png --with-fit || echo "plot failed"
[ -f results/analysis_gpu-ewald/transition.json ] && cp results/analysis_gpu-ewald/transition.json results/analysis_gpu-ewald/transition-ewald.json
echo "=== transition (ewald) ==="; cat results/analysis_gpu-ewald/transition.json || true
SBATCH
)"
echo "Submitted ewald analysis on rtx (afterany:${array_job}): $analysis_job"
echo "Watch: squeue -u $USER | grep dip_ewald"

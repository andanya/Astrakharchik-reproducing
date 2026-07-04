#!/usr/bin/env bash
# Submit the g2unity-stochrcfg-matching (-g2unity-stochrcfg) GPU DMC grid: near-square triangular solid
# cells, crystal localization fixed at the DMC-energy optimum (Lindemann ~0.22),
# Rmatch variationally optimized.  Same long-lived H200 worker-queue model.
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
mkdir -p logs logs/g2unity-stochrcfg runs configs/gpu_g2unity-stochrcfg results/gpu_g2unity-stochrcfg results/analysis_gpu-g2unity-stochrcfg

module load "$PYMOD" 2>/dev/null || true

PYTHONPATH=src ./.venv/bin/python gpu_work/make_grid-g2unity-stochrcfg.py \
  --config-dir configs/gpu_g2unity-stochrcfg \
  --results-dir results/gpu_g2unity-stochrcfg \
  --manifest runs/gpu_g2unity-stochrcfg_manifest.txt

NJOBS="$(wc -l < runs/gpu_g2unity-stochrcfg_manifest.txt | tr -d ' ')"
echo "Manifest has $NJOBS configs; launching $NWORKERS H200 worker(s)."

export PROJECT_DIR PYMOD BOOTSTRAP

array_job="$(
  sbatch --parsable \
    --account="$ACCOUNT" --job-name=dip_g2u_w --partition="$PARTITION" \
    --gpus="$GPU_SPEC" --time="$JOB_TIME" --cpus-per-task="$CPUS" --mem="$JOB_MEM" \
    --array="1-${NWORKERS}" \
    --output="logs/g2unity-stochrcfg/pw_%A_%a.out" --error="logs/g2unity-stochrcfg/pw_%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"
module load "$PYMOD" 2>/dev/null || true
W="${SLURM_ARRAY_TASK_ID}"
LOCKDIR="results/gpu_g2unity-stochrcfg/.locks/${SLURM_ARRAY_JOB_ID}"
mkdir -p "$LOCKDIR"
echo "[$(date)] g2unity-stochrcfg worker ${W} on $(hostname)"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader || true
processed=0
while read -r name; do
  [ -z "$name" ] && continue
  out="results/gpu_g2unity-stochrcfg/${name}.json"
  [ -s "$out" ] && continue
  mkdir "$LOCKDIR/${name}" 2>/dev/null || continue
  echo "[$(date)] g2unity-stochrcfg worker ${W} -> ${name}"
  if PYTHONPATH=src ./.venv/bin/python gpu_work/run_gpu-g2unity-stochrcfg.py \
       "configs/gpu_g2unity-stochrcfg/${name}.yaml" --output "$out" --progress-every 8000; then
    processed=$((processed+1))
  else
    echo "[$(date)] g2unity-stochrcfg worker ${W} FAILED ${name}"
  fi
done < runs/gpu_g2unity-stochrcfg_manifest.txt
echo "[$(date)] g2unity-stochrcfg worker ${W} finished; processed ${processed} config(s)"
SBATCH
)"
echo "Submitted g2unity-stochrcfg worker array: $array_job (1-${NWORKERS})"

analysis_job="$(
  sbatch --parsable \
    --account="$ACCOUNT" --job-name=dip_g2u_analysis --partition="$ANALYSIS_PARTITION" \
    --dependency="afterany:${array_job}" --time="01:00:00" --cpus-per-task=4 --mem="16G" \
    --output="logs/g2unity-stochrcfg/analysis_%j.out" --error="logs/g2unity-stochrcfg/analysis_%j.err" <<'SBATCH'
#!/usr/bin/env bash
set -uo pipefail
cd "$PROJECT_DIR"
module load "$PYMOD" 2>/dev/null || true
echo "[$(date)] g2unity-stochrcfg analysis over results/gpu_g2unity-stochrcfg ($(ls results/gpu_g2unity-stochrcfg/*.json 2>/dev/null | wc -l) JSONs)"
PYTHONPATH=src ./.venv/bin/python -m dipoles2d.cli analyze results/gpu_g2unity-stochrcfg \
  --output-dir results/analysis_gpu-g2unity-stochrcfg --bootstrap "$BOOTSTRAP" || echo "analyze failed"
PYTHONPATH=src ./.venv/bin/python scripts/plot_fig1.py results/gpu_g2unity-stochrcfg \
  --output results/analysis_gpu-g2unity-stochrcfg/fig1_energy-g2unity-stochrcfg.png --with-fit || echo "plot failed"
if [ -f results/analysis_gpu-g2unity-stochrcfg/transition.json ]; then
  cp results/analysis_gpu-g2unity-stochrcfg/transition.json results/analysis_gpu-g2unity-stochrcfg/transition-g2unity-stochrcfg.json
fi
echo "=== transition (g2unity-stochrcfg-matching) ==="
cat results/analysis_gpu-g2unity-stochrcfg/transition.json || true
SBATCH
)"
echo "Submitted analysis (afterany:${array_job}): $analysis_job"
echo "Watch:   squeue -u $USER | grep dip_g2u"
echo "Results: results/gpu_g2unity-stochrcfg/*.json  ->  results/analysis_gpu-g2unity-stochrcfg/transition-g2unity-stochrcfg.json"

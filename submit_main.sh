#!/usr/bin/env bash
set -euo pipefail

# Edit if your Slurm account must be explicit, e.g. ACCOUNT=pi_somenetid
ACCOUNT="${ACCOUNT:-}"

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
PARTITION="${PARTITION:-day}"

FIG1_TIME="${FIG1_TIME:-23:50:00}"
FIG4_TIME="${FIG4_TIME:-23:50:00}"
FIG1_MEM="${FIG1_MEM:-8G}"
FIG4_MEM="${FIG4_MEM:-16G}"
FIG1_CONCURRENCY="${FIG1_CONCURRENCY:-64}"
FIG4_CONCURRENCY="${FIG4_CONCURRENCY:-32}"
BOOTSTRAP="${BOOTSTRAP:-5000}"

cd "$PROJECT_DIR"
mkdir -p logs runs results/fig1 results/fig4 results/analysis_fig1 results/analysis_fig4 configs/generated

module purge || true
module load Python || true

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user uv
  export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --frozen --group dev || uv sync --group dev
uv run pytest

uv run python scripts/render_config_grid.py \
  configs/production/fig1_energy_grid.yaml \
  --output-dir configs/generated/fig1 \
  --results-dir results/fig1 \
  --commands-output runs/fig1_commands.sh

uv run python scripts/render_config_grid.py \
  configs/production/fig4_obdm_grid.yaml \
  --output-dir configs/generated/fig4 \
  --results-dir results/fig4 \
  --commands-output runs/fig4_commands.sh

FIG1_N="$(wc -l < runs/fig1_commands.sh | tr -d ' ')"
FIG4_N="$(wc -l < runs/fig4_commands.sh | tr -d ' ')"

ACCOUNT_ARGS=()
if [[ -n "$ACCOUNT" ]]; then
  ACCOUNT_ARGS+=(--account "$ACCOUNT")
fi

export PROJECT_DIR BOOTSTRAP

fig1_job="$(
  sbatch --parsable "${ACCOUNT_ARGS[@]}" \
    --job-name=dip_fig1 \
    --partition="$PARTITION" \
    --time="$FIG1_TIME" \
    --cpus-per-task=1 \
    --mem="$FIG1_MEM" \
    --array="1-${FIG1_N}%${FIG1_CONCURRENCY}" \
    --output="logs/fig1_%A_%a.out" \
    --error="logs/fig1_%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail
cd "$PROJECT_DIR"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

source .venv/bin/activate
cmd="$(sed -n "${SLURM_ARRAY_TASK_ID}p" runs/fig1_commands.sh)"
cmd="${cmd#uv run }"
echo "[$(date)] $cmd"
eval "$cmd"
SBATCH
)"

fig4_job="$(
  sbatch --parsable "${ACCOUNT_ARGS[@]}" \
    --job-name=dip_fig4 \
    --partition="$PARTITION" \
    --time="$FIG4_TIME" \
    --cpus-per-task=1 \
    --mem="$FIG4_MEM" \
    --array="1-${FIG4_N}%${FIG4_CONCURRENCY}" \
    --output="logs/fig4_%A_%a.out" \
    --error="logs/fig4_%A_%a.err" <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail
cd "$PROJECT_DIR"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

source .venv/bin/activate
cmd="$(sed -n "${SLURM_ARRAY_TASK_ID}p" runs/fig4_commands.sh)"
cmd="${cmd#uv run }"
echo "[$(date)] $cmd"
eval "$cmd"
SBATCH
)"

analysis_job="$(
  sbatch --parsable "${ACCOUNT_ARGS[@]}" \
    --job-name=dip_analysis \
    --partition="$PARTITION" \
    --dependency="afterok:${fig1_job}" \
    --time="02:00:00" \
    --cpus-per-task=1 \
    --mem="8G" \
    --output="logs/analysis_%j.out" \
    --error="logs/analysis_%j.err" <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail
cd "$PROJECT_DIR"
source .venv/bin/activate

dipoles2d analyze results/fig1 \
  --output-dir results/analysis_fig1 \
  --bootstrap "$BOOTSTRAP"

python scripts/plot_fig1.py results/fig1 \
  --output results/analysis_fig1/fig1_energy.png \
  --with-fit
SBATCH
)"

fig4_post_job="$(
  sbatch --parsable "${ACCOUNT_ARGS[@]}" \
    --job-name=dip_fig4_post \
    --partition="$PARTITION" \
    --dependency="afterok:${fig4_job}" \
    --time="02:00:00" \
    --cpus-per-task=1 \
    --mem="8G" \
    --output="logs/fig4_post_%j.out" \
    --error="logs/fig4_post_%j.err" <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail
cd "$PROJECT_DIR"
source .venv/bin/activate

python scripts/postprocess_fig4.py results/fig4/*.summary.json \
  --csv-output results/analysis_fig4/fig4_condensate.csv \
  --plot-output results/analysis_fig4/fig4_condensate.png
SBATCH
)"

echo "Submitted:"
echo "  Fig. 1 array:      $fig1_job"
echo "  Fig. 4 array:      $fig4_job"
echo "  Fig. 1 analysis:   $analysis_job"
echo "  Fig. 4 postprocess:$fig4_post_job"

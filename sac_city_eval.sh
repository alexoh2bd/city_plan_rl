#!/bin/bash
#SBATCH --job-name=sac_city_eval
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x/%j.out
#SBATCH --error=logs/%x/%j.err

set -euo pipefail

cd /home/users/aho13/city_plan_rl/

UV="${HOME}/.local/bin/uv"
"$UV" sync --frozen
source .venv/bin/activate

# python SAC.py

# Find the last checkpoint written by SAC.py (phase_3_3 is the final training env).
LAST_CKPT=$(ls -t data/city/citylearn_challenge_2023_phase_3_1/epoch_*.pt 2>/dev/null | head -1)
if [[ -z "$LAST_CKPT" ]]; then
    echo "WARNING: no SAC checkpoint found, running eval without SAC agent"
    python eval_kpis.py --wandb --wandb-run "neighborhood_kpis_${SLURM_JOB_ID}"
else
    echo "Evaluating with checkpoint: $LAST_CKPT"
    python eval_kpis.py \
        --sac-checkpoint "$LAST_CKPT" \
        --wandb \
        --wandb-run "neighborhood_kpis_${SLURM_JOB_ID}" \
        --out-csv "data/kpi_${SLURM_JOB_ID}.csv"
fi
uv run python eval_phase_transfer.py \
  --checkpoint data/city/citylearn_challenge_2023_phase_3_1/epoch_0030.pt \
  --viz-dir data/viz/phase_transfer_run1 \
  --out-csv data/kpi_phase_transfer.csv
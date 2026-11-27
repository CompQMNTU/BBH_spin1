#!/bin/bash
# Check runs of configs/check_seeds.yaml (one entry per array task) or, with JCHI=1,
# configs/check_jchi.yaml (array task k runs entries 2k then 2k+1: J_chi != 0, then the warm start).
# Needs the CUDA env built (scripts/slurm/pytest.sbatch does it):
#   sbatch --array=0-14 scripts/slurm/check_seeds.sbatch configs/check_seeds.yaml
#   JCHI=1 sbatch --array=0-1 scripts/slurm/check_seeds.sbatch configs/check_jchi.yaml
# SET adds --set overrides, e.g. to fit the 2 h dev partition:
#   SET="max_hours=1.6" sbatch -p dev --time=02:00:00 --array=0-14 scripts/slurm/check_seeds.sbatch configs/check_seeds.yaml
#SBATCH --job-name=bbh-check
#SBATCH --partition=normal
#SBATCH --account=acd114041
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
CONFIG=$1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
ID=${SLURM_ARRAY_TASK_ID:-0}
echo "node $(hostname) at $(date -Is), commit $(git rev-parse --short HEAD), $CONFIG task $ID"
timeout 60 nvidia-smi -L 2>/dev/null || true
EXTRA=(); for kv in ${SET:-}; do EXTRA+=(--set "$kv"); done
if [ -n "${JCHI:-}" ]; then IDX=($((2 * ID)) $((2 * ID + 1))); else IDX=("$ID"); fi
TIME=(); [ -x /usr/bin/time ] && TIME=(/usr/bin/time -v)  # peak host memory for the budget
for i in "${IDX[@]}"; do
    "${TIME[@]}" uv run --no-sync --extra cuda bbh-run "$CONFIG" --index "$i" --set threads=4 "${EXTRA[@]}"
done

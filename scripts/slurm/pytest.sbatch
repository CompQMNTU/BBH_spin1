#!/bin/bash
# Test suite on a compute node (never on the login node). Builds the CUDA env first, so later
# jobs can run with `uv run --no-sync --extra cuda`.
#   sbatch scripts/slurm/pytest.sbatch                      # default suite + slow tests of SELECT
#   SELECT="tests/test_chirality.py" sbatch scripts/slurm/pytest.sbatch
#   REGEN=1 sbatch scripts/slurm/pytest.sbatch             # first rewrite tests/data/contract (harness fixtures)
#SBATCH --job-name=bbh-pytest
#SBATCH --partition=dev
#SBATCH --account=acd114041
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
echo "node $(hostname) at $(date -Is), commit $(git rev-parse --short HEAD)"
uv sync --extra cuda
rc=0
if [ -n "${REGEN:-}" ]; then uv run --no-sync --extra cuda python scripts/make_contract_fixtures.py || rc=$?; fi
uv run --no-sync --extra cuda pytest -q || rc=$?
uv run --no-sync --extra cuda pytest -q -m slow ${SELECT:-tests/test_chirality.py} || rc=$?
echo "done at $(date -Is), rc=$rc"
exit $rc

#!/bin/bash
#SBATCH --job-name=SP_ARRAY
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=64:00:00
#SBATCH --array=0-40
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

# ---- environment ----
module purge
module load miniconda3
module load cuda/11.8.0
conda activate rnaseq

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTORCH_NUM_THREADS=1

# ---- user-configurable paths ----
DATA_ROOT=${DATA_ROOT:-/path/to/spatial_proteomics_dataset}
OUT_ROOT=${OUT_ROOT:-./SP_out_voronoi_mgwr}
SCRIPT=${SCRIPT:-SP7.py}

# ---- enumerate spatial points ----
POINTS=($(ls -d "${DATA_ROOT}"/[Pp]oint*))
POINT_DIR=${POINTS[$SLURM_ARRAY_TASK_ID]}

echo "Running MGWR for ${POINT_DIR}"

python "${SCRIPT}" \
    --point "${POINT_DIR}" \
    --outdir "${OUT_ROOT}/${SLURM_ARRAY_TASK_ID}" \
    --single-predictor

echo "Completed ${POINT_DIR}"


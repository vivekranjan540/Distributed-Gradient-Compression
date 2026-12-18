#!/bin/bash
#SBATCH --job-name=single_cnn
#SBATCH --partition=full            # change to your cluster's partition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
set -e
source "${VENV:-$HOME/.venv}/bin/activate"   # set VENV to your virtual environment
cd "$SLURM_SUBMIT_DIR"
python baseline/single_node.py --epochs 5 --lr 0.01

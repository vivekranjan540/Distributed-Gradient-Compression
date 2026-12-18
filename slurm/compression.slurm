#!/bin/bash
#SBATCH --job-name=compression
#SBATCH --partition=full            # change to your cluster's partition
#SBATCH --nodes=10
#SBATCH --ntasks=10
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
set -e
source "${VENV:-$HOME/.venv}/bin/activate"   # set VENV to your virtual environment
cd "$SLURM_SUBMIT_DIR"
srun --mpi=pmix_v5 python compression/python/compression_experiment.py --batches 50 --alpha 0.5 --bin 16

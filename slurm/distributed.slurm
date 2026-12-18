#!/bin/bash
#SBATCH --job-name=distributed_cnn
#SBATCH --partition=full            # change to your cluster's partition
#SBATCH --nodes=10
#SBATCH --ntasks=10
#SBATCH --ntasks-per-node=1         # one worker per node
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
set -e
source "${VENV:-$HOME/.venv}/bin/activate"   # set VENV to your virtual environment
cd "$SLURM_SUBMIT_DIR"
# Example: sbatch --export=ALL,EPOCHS=15,LR=0.1 slurm/distributed.slurm
srun --mpi=pmix_v5 python baseline/distributed_train.py --epochs "${EPOCHS:-5}" --lr "${LR:-0.1}"

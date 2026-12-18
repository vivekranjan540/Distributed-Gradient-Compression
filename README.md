# Distributed Gradient Compression on a CPU Cluster

**Master's Thesis Project (CS699), IIT Ropar** · Guide: Dr. Jagpreet Singh
Topic: *Distributed Learning on Clustered Systems*

Data-parallel training spreads the work across machines, but after every step each worker has to exchange its full gradient with all the others. This project measures that communication cost on a 10-node SLURM cluster and builds a gradient compressor to cut it.

## Highlights

- **Distributed training from scratch:** synchronous data-parallel training of a CNN with MPI (`mpi4py` Allreduce) on up to 10 cluster nodes.
- **Faster and more accurate than one machine:** 98.46% test accuracy in 92.44 s on 10 nodes, against 96.77% in 142 to 154 s on a single node.
- **Found and fixed the accuracy drop:** 10 workers cut optimizer updates from 4,690 to 470 per worker (71.12% accuracy). Tuning learning rate and epochs recovered it.
- **Measured the communication cost:** 434,472 bytes per worker per step, about 1.95 GB over 5 epochs on 10 workers, growing linearly with steps.
- **Built a gradient compressor (C++ and PyTorch):** threshold selection, per-bin INT8 quantization and residual error feedback. On real CNN gradients it shrinks gradient data by **60% at 35% relative error**, and by up to **80%** with larger bins.

**Tech:** Python, PyTorch, MPI (mpi4py), C++17, SLURM, Linux HPC cluster.

---

## 1. Setup

| Item | Value |
| --- | --- |
| Model | SimpleCNN: Conv(1→16, 3×3) → MaxPool → Conv(16→32, 3×3) → MaxPool → FC(800→128) → FC(128→10) |
| Parameters | 108,618 (FP32) |
| Data | MNIST, 60,000 train / 10,000 test |
| Training | SGD, cross-entropy, local batch 64 per worker |
| Cluster | SLURM, CPU nodes, 1 worker per node, 4 CPU threads per worker |
| Synchronization | After each backward pass, every gradient tensor is summed with MPI Allreduce and divided by the number of workers |

## 2. Single node vs 10 workers

With 10 workers the global batch grows to 640, so each worker makes only 470 updates in 5 epochs instead of 4,690. At learning rate 0.01, accuracy falls to 71.12%. A larger learning rate or more epochs brings it back.

![Accuracy vs epochs and time](results/figures/accuracy_vs_epochs.png)

10 workers, global batch 640 (single node, 5 epochs, lr 0.01: **96.77%**, 142 to 154 s):

| Epochs | Updates / worker | lr 0.01 | lr 0.05 | lr 0.1 | Gradient data (all workers) |
| --- | --- | --- | --- | --- | --- |
| 5 | 470 | 71.12%, 27.79 s | 94.33%, 27.18 s | 96.75%, 27.81 s | 1,947.42 MiB |
| 10 | 940 | 89.64%, 55.46 s | 96.62%, 55.29 s | 97.71%, 60.05 s | 3,894.84 MiB |
| 15 | 1,410 | 91.87%, 83.88 s | 97.55%, 85.46 s | **98.46%, 92.44 s** | 5,842.26 MiB |
| 20 | 1,880 | 93.66%, 112.16 s | 97.86%, 117.78 s | 98.29%, 121.65 s | 7,789.68 MiB |
| 25 | 2,350 | 94.79%, 140.46 s | 98.36%, 154.06 s | 98.70%, 154.13 s | 9,737.10 MiB |

- Training time grows linearly with the number of updates.
- Once the global batch is large, learning rate matters most: lr 0.1 reaches single-node accuracy in 5 epochs (96.75% in 27.81 s, about 5× faster).
- Repeated runs gave identical accuracy and times within about 3%.

All runs are in [`results/results.csv`](results/results.csv), with the raw SLURM output in [`results/logs/`](results/logs).

## 3. How much data is communicated?

```
gradient per worker per update = 108,618 parameters × 4 bytes = 434,472 bytes
5 epochs on 10 workers          = 434,472 × 470 updates × 10 workers ≈ 1,947.42 MiB
```

This is the gradient data passed to Allreduce. It depends only on the number of updates, not on the learning rate. A ring Allreduce actually sends about 2(N−1)/N times this per worker over the network.

## 4. Gradient compression

Instead of sending every FP32 gradient value, each worker sends only the large values of each small block, in 8-bit form, and keeps what it did not send for the next step.

```
U   = G + R                                  add the residual left from the previous step
M_b = max |U_i| in bin b                     largest value in each bin of B values
send i  if |U_i| >= alpha · M_b              keep only the large values (both signs)
s_b = M_b / 127                              one scale per bin
q_i = clip(round(U_i / s_b), -127, 127)      8-bit value
Û_i = q_i · s_b if sent, else 0              what the receiver rebuilds
R   = U − Û                                  residual kept for the next step
```

Each packet holds the INT32 positions, the INT8 values and one FP32 scale per bin. Its size is `5K + 4B` bytes for K values sent and B bins.

The method is inspired by the ADL compression scheme of Singh et al. [1]. Three changes make it well-defined:
- The selection rule is symmetric, so large negative gradients are sent too. The paper's rule (`residue + 2W ≥ max`) only ever keeps positive values when the residual is zero.
- The quantizer is an explicit per-bin INT8.
- Decompression is defined: positions and per-bin scales rebuild the gradient exactly as the sender reconstructs it.

### Results

![Compression trade-off](results/figures/compression_tradeoff.png)

**Real gradients.** SimpleCNN gradients for all 8 layers, 2 workers, 100 training steps each, from `compression_experiment.py`:

| alpha | Bin size | Values sent | Size reduction | Relative L2 error |
| --- | --- | --- | --- | --- |
| 0.25 | 16 | 44.57% | 38.04% | 13.78% |
| 0.50 | 8 | 34.39% | 44.52% | 28.90% |
| **0.50** | **16** | **26.96%** | **60.05%** | **35.43%** |
| 0.50 | 32 | 21.12% | 70.47% | 40.85% |
| 0.50 | 64 | 14.94% | 79.76% | 47.88% |
| 0.75 | 16 | 13.69% | 76.63% | 61.88% |

**Synthetic gradients.** 127 vectors × 127 values, uniform in [−1, 1], from `compressor.cpp --sweep`:

| alpha | Bin size | Values sent | Size reduction | Relative L2 error |
| --- | --- | --- | --- | --- |
| 0.10 | 16 | 90.66% | −19.63% | 2.89% |
| 0.25 | 16 | 76.36% | −1.75% | 11.45% |
| 0.50 | 16 | 52.97% | 27.48% | 32.29% |
| 0.75 | 16 | 29.70% | 56.57% | 59.15% |
| 0.90 | 16 | 15.93% | 73.78% | 77.51% |
| 0.50 | 4 | 62.19% | −2.93% | 25.17% |
| 0.50 | 8 | 55.86% | 17.57% | 29.86% |
| 0.50 | 32 | 51.33% | 32.69% | 33.85% |
| 0.50 | 64 | 50.50% | 35.30% | 34.67% |

What the results show:
- Real gradients compress much better than uniform random data. Most values in a bin are small next to its largest value, so far fewer pass the threshold.
- A higher alpha or larger bins send less data but rebuild the gradient less accurately.
- The 4-byte position of each value is the main overhead. Plain INT8 of the whole gradient already saves 75%, so a cheaper position encoding (a bitmap, or a 1-byte offset inside the bin) is the next improvement.
- The C++ and PyTorch versions give identical outputs on the same input.

## 5. Repository layout

```
common/
  simple_cnn.py                     the CNN
  data.py                           MNIST loading, per-worker split, evaluation
baseline/
  single_node.py                    single-machine baseline
  distributed_train.py              MPI data-parallel training + communication counting
compression/
  cpp/compressor.cpp                C++ compressor + synthetic experiment
  python/gradient_compressor.py     PyTorch compressor (compress / decompress)
  python/compression_experiment.py  measures compression on real gradients during MPI training
slurm/                              job scripts for the cluster
results/
  results.csv                       all training runs
  logs/                             raw SLURM output of every cluster run
  figures/                          charts and the script that draws them
mpi_basics/                         small mpi4py examples: send/recv, bcast, scatter, gather, reduce, allreduce
docs/end_semester_presentation.pdf
```

## 6. How to run

Run every command from the repository root. MNIST downloads automatically into `./data`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # needs an MPI library (e.g. OpenMPI or MPICH) for mpi4py

# single node
python baseline/single_node.py --epochs 5 --lr 0.01

# 4 workers on one machine
mpirun -np 4 python baseline/distributed_train.py --epochs 5 --lr 0.1

# 10 nodes on SLURM (set the partition in the script; VENV points to your virtual environment)
sbatch --export=ALL,VENV=$PWD/.venv,EPOCHS=15,LR=0.1 slurm/distributed.slurm

# compression on real gradients
mpirun -np 2 python compression/python/compression_experiment.py --batches 100 --alpha 0.5 --bin 16

# C++ compressor
g++ -O2 -std=c++17 -o compressor compression/cpp/compressor.cpp
./compressor --sweep
```

## 7. Limitations and next steps

- Compression is measured alongside training but does not yet replace Allreduce, so its effect on accuracy and training time is still to be measured.
- Data reduction is computed from packet size, not measured on the network.
- Next steps:
  - Send compressed packets with Allgather, decompress and average them on every worker, and keep the residual across steps.
  - Replace the 4-byte positions with a bitmap.
  - Time communication separately from computation.
  - Compare against PyTorch DDP's bucketed, overlapped Allreduce.

## References

1. V. K. Singh, J. Singh, R. S. Rathore, D. Nema, "Gradient-Based Compression and Approximate Computing for Deep Network Optimization in Multimedia Data Processing," *IEEE Transactions on Consumer Electronics*, 72(1), pp. 1699–1710, 2026. doi:10.1109/TCE.2026.3656716
2. C. Yu et al., "Distributed Learning over Unreliable Networks," ICML 2019.
3. T. Gu, J. Fei, M. Canini, "OmNICCL: Zero-cost Sparse AllReduce with Direct Cache Access and SmartNICs," SIGCOMM NAIC 2024.
4. M. Khalilov et al., "Network-Offloaded Bandwidth-Optimal Broadcast and Allgather for Distributed AI," SC24.
5. Y. Lin et al., "Deep Gradient Compression," ICLR 2018.
6. D. Alistarh et al., "QSGD: Communication-Efficient SGD via Gradient Quantization and Encoding," NeurIPS 2017.

## Author

**Vivek Ranjan**, IIT Ropar

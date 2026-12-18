"""Measure the compressor on real SimpleCNN gradients during MPI training.

Each worker trains on its own slice of MNIST with normal (uncompressed)
Allreduce, so training is unchanged. At every update it also compresses its
local gradient for every parameter tensor and records how much data the
compressed packets would need and how close the reconstruction is.
Compressed gradients are NOT used for the update, so the residual is reset at
every step (carrying it only makes sense once the compressed gradient is the
one applied).

Usage (from the repository root):
    mpirun -np 2 python compression/python/compression_experiment.py --batches 50 --alpha 0.5 --bin 16
"""
import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from mpi4py import MPI
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from common.data import mnist, worker_slice  # noqa: E402
from common.simple_cnn import SimpleCNN  # noqa: E402
from gradient_compressor import compress, decompress  # noqa: E402

MIB = 1024 ** 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=50, help="training steps per worker")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--bin", type=int, default=16)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--data-dir", default="./data")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank, world_size = comm.Get_rank(), comm.Get_size()
    torch.set_num_threads(args.threads)

    if rank == 0:
        mnist(args.data_dir)
    comm.Barrier()
    train_dataset, _ = mnist(args.data_dir)
    loader = DataLoader(worker_slice(train_dataset, rank, world_size),
                        batch_size=args.batch_size, shuffle=True)

    torch.manual_seed(0)
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr)

    stats = torch.zeros(5, dtype=torch.float64)  # values, kept, fp32 bytes, packet bytes, sq err
    sq_norm = 0.0
    steps = 0
    model.train()
    data = iter(loader)
    while steps < args.batches:
        try:
            images, labels = next(data)
        except StopIteration:
            data = iter(loader)
            continue
        loss = criterion(model(images), labels)
        optimizer.zero_grad()
        loss.backward()

        for p in model.parameters():
            u = p.grad.flatten()
            packet, _ = compress(p.grad, torch.zeros(u.numel()), args.bin, args.alpha)
            rec = decompress(packet)
            stats += torch.tensor([u.numel(), packet.values.numel(), 4 * u.numel(),
                                   packet.num_bytes(), (u - rec).pow(2).sum().item()],
                                  dtype=torch.float64)
            sq_norm += u.pow(2).sum().item()

            comm.Allreduce(MPI.IN_PLACE, p.grad.numpy(), op=MPI.SUM)
            p.grad /= world_size
        optimizer.step()
        steps += 1

    total = torch.from_numpy(comm.allreduce(stats.numpy(), op=MPI.SUM))
    total_norm = comm.allreduce(sq_norm, op=MPI.SUM)
    if rank == 0:
        values, kept, fp32_bytes, packet_bytes, sq_err = total.tolist()
        print("Compression on real SimpleCNN gradients")
        print(f"Workers: {world_size}, steps per worker: {steps}, alpha: {args.alpha}, bin: {args.bin}")
        print(f"Selection rate: {100 * kept / values:.2f}%")
        print(f"FP32 gradient data: {fp32_bytes / MIB:.2f} MiB")
        print(f"Compressed packets: {packet_bytes / MIB:.2f} MiB")
        print(f"Data-size reduction: {100 * (1 - packet_bytes / fp32_bytes):.2f}%")
        print(f"Relative L2 error: {100 * (sq_err / total_norm) ** 0.5:.2f}%")


if __name__ == "__main__":
    main()

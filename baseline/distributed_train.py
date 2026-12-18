"""Synchronous data-parallel training of SimpleCNN with MPI (mpi4py).

Every worker trains on its own 1/N slice of MNIST. After each backward pass the
gradient of every parameter tensor is summed across workers with MPI Allreduce
and divided by N, so all workers apply the same update and stay identical.
The script also counts the gradient bytes each worker passes to Allreduce.

Usage (from the repository root):
    mpirun -np 4 python baseline/distributed_train.py --epochs 5 --lr 0.1
On SLURM see slurm/distributed.slurm.
"""
import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim
from mpi4py import MPI
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.data import evaluate, mnist, worker_slice  # noqa: E402
from common.simple_cnn import SimpleCNN  # noqa: E402

MIB = 1024 ** 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=64, help="local batch size per worker")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data-dir", default="./data")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank, world_size = comm.Get_rank(), comm.Get_size()
    torch.set_num_threads(args.threads)

    # Rank 0 downloads MNIST first so workers do not race on the same files.
    if rank == 0:
        mnist(args.data_dir)
    comm.Barrier()
    train_dataset, test_dataset = mnist(args.data_dir)
    train_loader = DataLoader(worker_slice(train_dataset, rank, world_size),
                              batch_size=args.batch_size, shuffle=True)

    torch.manual_seed(0)  # same initial weights on every worker
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr)

    updates = 0
    gradient_bytes = 0  # logical gradient payload this worker passes to Allreduce

    comm.Barrier()
    start = time.time()
    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for images, labels in train_loader:
            loss = criterion(model(images), labels)
            optimizer.zero_grad()
            loss.backward()

            for parameter in model.parameters():
                if parameter.grad is None:
                    continue
                gradient_bytes += parameter.grad.numel() * parameter.grad.element_size()
                comm.Allreduce(MPI.IN_PLACE, parameter.grad.numpy(), op=MPI.SUM)
                parameter.grad /= world_size

            optimizer.step()
            updates += 1
            total_loss += loss.item()
        if rank == 0:
            print(f"Epoch {epoch + 1}/{args.epochs}, Loss: {total_loss / len(train_loader):.4f}")
    comm.Barrier()
    training_time = time.time() - start

    total_gradient_bytes = comm.allreduce(gradient_bytes, op=MPI.SUM)

    if rank == 0:
        accuracy = evaluate(model, test_dataset)
        print("Distributed results")
        print(f"Workers: {world_size}")
        print(f"Epochs: {args.epochs}")
        print(f"Learning rate: {args.lr}")
        print(f"Local batch size: {args.batch_size}")
        print(f"Global batch size: {args.batch_size * world_size}")
        print(f"Optimizer updates per worker: {updates}")
        print(f"Training time: {training_time:.2f} seconds")
        print(f"Test accuracy: {accuracy:.2f}%")
        print(f"Gradient communication volume per worker: {gradient_bytes / MIB:.2f} MiB")
        print(f"Aggregate gradient communication volume: {total_gradient_bytes / MIB:.2f} MiB")


if __name__ == "__main__":
    main()

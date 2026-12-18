"""Single-node baseline: train SimpleCNN on MNIST with one worker.

Usage (from the repository root):
    python baseline/single_node.py --epochs 5 --lr 0.01
"""
import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.data import evaluate, mnist  # noqa: E402
from common.simple_cnn import SimpleCNN, count_parameters  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data-dir", default="./data")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    train_dataset, test_dataset = mnist(args.data_dir)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr)

    updates = 0
    start = time.time()
    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for images, labels in train_loader:
            loss = criterion(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            updates += 1
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{args.epochs}, Loss: {total_loss / len(train_loader):.4f}")
    training_time = time.time() - start

    accuracy = evaluate(model, test_dataset)
    print("Single-node results")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")
    print(f"Batch size: {args.batch_size}")
    print(f"Optimizer updates: {updates}")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Test accuracy: {accuracy:.2f}%")
    print("Communication volume: 0.00 MiB")


if __name__ == "__main__":
    main()

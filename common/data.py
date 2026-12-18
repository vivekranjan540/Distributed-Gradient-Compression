"""MNIST loading helpers shared by the experiments."""
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def mnist(data_dir="./data"):
    transform = transforms.ToTensor()
    train = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    return train, test


def worker_slice(dataset, rank, world_size):
    """Give each rank a contiguous 1/N slice; the last rank also takes the remainder."""
    per_worker = len(dataset) // world_size
    start = rank * per_worker
    end = len(dataset) if rank == world_size - 1 else start + per_worker
    return Subset(dataset, list(range(start, end)))


def evaluate(model, test_dataset, batch_size=64):
    import torch
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            predicted = model(images).argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total

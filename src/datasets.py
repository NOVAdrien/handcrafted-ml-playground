import torch


def get_single_point():
    inputs = torch.tensor([[1.0, 2.0]])
    gt = torch.tensor([2.0])
    return inputs, gt


def get_xor():
    inputs = torch.tensor([
        [1.0, 1.0],
        [1.0, 2.0],
        [2.0, 1.0],
        [2.0, 2.0],
    ])
    gt = torch.tensor([0.0, 1.0, 1.0, 0.0])
    return inputs, gt


def get_three_classes(n_per_class=20):
    c0 = torch.randn(n_per_class, 2) * 0.4 + torch.tensor([1.0, 1.0])
    c1 = torch.randn(n_per_class, 2) * 0.4 + torch.tensor([3.0, 1.0])
    c2 = torch.randn(n_per_class, 2) * 0.4 + torch.tensor([2.0, 3.0])

    inputs = torch.cat([c0, c1, c2], dim=0)
    gt = torch.cat([
        torch.zeros(n_per_class),
        torch.ones(n_per_class),
        torch.full((n_per_class,), 2),
    ])
    return inputs, gt


def split_dataset(inputs, gt, split=(0.8, 0.2)):
    n = inputs.shape[0]
    indices = torch.randperm(n)
    k = int(split[0] * n)
    train_idx = indices[:k]
    test_idx = indices[k:]
    return inputs[train_idx], gt[train_idx], inputs[test_idx], gt[test_idx]

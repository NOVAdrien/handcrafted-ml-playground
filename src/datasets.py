import torch

def get_single_point():
    input = torch.tensor([[1.0, 2.0]])
    gt = torch.tensor([[1.0, 0.0, 0.0]])
    return input, gt

def get_xor():
    inputs = torch.tensor([
        [1.0, 1.0],
        [1.0, 2.0],
        [2.0, 1.0],
        [2.0, 2.0],
    ])
    gt = torch.tensor([[0.0, 1.0, 0.0],
                       [1.0, 0.0, 0.0],
                       [1.0, 0.0, 0.0],
                       [0.0, 1.0, 0.0],
    ])
    return inputs, gt

def get_three_classes(n_per_class=20, seed=42):
    torch.manual_seed(seed)
    c0 = torch.randn(n_per_class, 2) * 0.4 + torch.tensor([1.0, 1.0])
    c1 = torch.randn(n_per_class, 2) * 0.4 + torch.tensor([3.0, 1.0])
    c2 = torch.randn(n_per_class, 2) * 0.4 + torch.tensor([2.0, 3.0])

    inputs = torch.cat([c0, c1, c2], dim=0)
    gt = torch.zeros(3 * n_per_class, 3)
    gt[:n_per_class, 0] = 1.0
    gt[n_per_class:2 * n_per_class, 1] = 1.0
    gt[2 * n_per_class:, 2] = 1.0
    return inputs, gt
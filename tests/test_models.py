from src.datasets import get_xor, get_three_classes
from src.perceptron import Perceptron


def test_perceptron_runs():
    inputs, gt = get_three_classes(n_per_class=5)
    p = Perceptron(mode="random", length=inputs.shape[1], n_classes=3, lr=0.1)
    p.train(inputs, gt, tol=0.05, tol_mode="mean", plot=False, anim=False)
    assert p.epoch > 0
from src.datasets import get_xor, get_three_classes
from src.perceptron import Perceptron, MLP


def test_perceptron_runs():
    inputs, gt = get_three_classes(n_per_class=5)
    p = Perceptron(mode="random", length=inputs.shape[1], n_classes=3, lr=0.1)
    p.train(inputs, gt, tol=0.05, tol_mode="mean", plot=False, anim=False)
    assert p.epoch > 0


def test_mlp_xor_test_output_shape():
    inputs, gt = get_xor()
    model = MLP(mode="random", length=inputs.shape[1], n_classes=3, lr=0.5, act="sigmoid")
    model.train(inputs, gt, plot=False, anim=False)
    preds = model.test(inputs=inputs)
    assert preds.shape == (inputs.shape[0],)
import pytest
import torch

from src.datasets import get_xor, get_three_classes
from src.perceptron import Perceptron, MLP


def test_perceptron_runs():
    inputs, gt = get_three_classes(n_per_class=5)
    p = Perceptron(mode="random", length=inputs.shape[1], n_classes=3, lr=0.1)
    p.train(inputs, gt, tol=0.05, plot=False, anim=False)
    assert p.epoch > 0


def test_perceptron_updates_weights():
    inputs, gt = get_three_classes(n_per_class=5)
    torch.manual_seed(42)
    p = Perceptron(mode="random", length=inputs.shape[1], n_classes=3, lr=0.1)
    initial_weights = p.weights.clone()
    p.train(inputs, gt, plot=False, anim=False)
    assert not torch.equal(p.weights, initial_weights)


def test_mlp_xor_test_output_shape():
    inputs, gt = get_xor()
    model = MLP(mode="random", length=inputs.shape[1], n_classes=3, lr=0.5, act="sigmoid")
    model.train(inputs, gt, plot=False, anim=False)
    preds = model.test(inputs=inputs)
    assert preds.shape == (inputs.shape[0],)


def test_mlp_solves_xor():
    inputs, gt = get_xor()
    torch.manual_seed(42)
    model = MLP(mode="random", length=inputs.shape[1], n_classes=3, lr=0.5, act="sigmoid")
    model.train(inputs, gt, tol=0.05, plot=False, anim=False)
    preds = model.test(inputs=inputs)
    assert torch.equal(preds, gt.long())


@pytest.mark.parametrize("act", ["sigmoid", "tanh", "relu"])
def test_mlp_activations_run(act):
    inputs, gt = get_xor()
    torch.manual_seed(42)
    model = MLP(mode="random", length=inputs.shape[1], n_classes=3, lr=0.1, act=act)
    model.train(inputs, gt, plot=False, anim=False)
    preds = model.test(inputs=inputs)
    assert preds.shape == (inputs.shape[0],)


def test_mlp_history_matches_epochs():
    inputs, gt = get_xor()
    torch.manual_seed(42)
    model = MLP(mode="random", length=inputs.shape[1], n_classes=3, lr=0.5, act="sigmoid")
    model.train(inputs, gt, tol=0.05, plot=False, anim=False)
    assert len(model.history) == model.epoch + 1


def test_mlp_threshold_raises_on_train():
    inputs, gt = get_xor()
    model = MLP(mode="random", length=inputs.shape[1], n_classes=2, act="threshold")
    with pytest.raises(ValueError):
        model.train(inputs, gt, plot=False, anim=False)


def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        Perceptron(mode="invalid", length=2, n_classes=2)
    with pytest.raises(ValueError):
        MLP(mode="invalid", length=2, n_classes=2)


def test_invalid_activation_raises():
    with pytest.raises(ValueError):
        MLP(mode="random", length=2, n_classes=2, act="invalid")


def test_three_classes_shapes():
    inputs, gt = get_three_classes(n_per_class=10)
    assert inputs.shape == (30, 2)
    assert gt.shape == (30,)

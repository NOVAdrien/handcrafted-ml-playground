import pytest
import torch

from src.datasets import get_xor, get_three_classes, split_dataset
from src.perceptron import Perceptron, MLP


def test_perceptron_runs():
    inputs, gt = get_three_classes(n_per_class=5)
    p = Perceptron(mode="random", length=inputs.shape[1], nb_classes=3, lr=0.1)
    p.train(inputs, gt, tol=0.05, plot=False, anim=False)
    assert p.epoch > 0


def test_perceptron_updates_weights():
    inputs, gt = get_three_classes(n_per_class=5)
    torch.manual_seed(42)
    p = Perceptron(mode="random", length=inputs.shape[1], nb_classes=3, lr=0.1)
    initial_weights = p.weights.clone()
    p.train(inputs, gt, plot=False, anim=False)
    assert not torch.equal(p.weights, initial_weights)


def test_mlp_xor_test_output_shape():
    inputs, gt = get_xor()
    model = MLP(mode="random", layer_sizes=[inputs.shape[1], 3, 3], lr=0.5, act="sigmoid")
    model.train(inputs, gt, epochs=100, momentum=0.0, plot=False, anim=False)
    preds = model.test(inputs=inputs)
    assert preds.shape == (inputs.shape[0],)


def test_mlp_solves_xor():
    inputs, gt = get_xor()
    torch.manual_seed(42)
    model = MLP(mode="random", layer_sizes=[inputs.shape[1], 8, 2], lr=0.5, act="sigmoid")
    model.train(inputs, gt, epochs=1500, tol=0.05, momentum=0.0, plot=False, anim=False)
    preds = model.test(inputs=inputs)
    assert torch.equal(preds, gt.long())


@pytest.mark.parametrize("act", ["sigmoid", "tanh", "relu"])
def test_mlp_activations_run(act):
    inputs, gt = get_xor()
    torch.manual_seed(42)
    model = MLP(mode="random", layer_sizes=[inputs.shape[1], 4, 2], lr=0.1, act=act)
    model.train(inputs, gt, epochs=100, momentum=0.0, plot=False, anim=False)
    preds = model.test(inputs=inputs)
    assert preds.shape == (inputs.shape[0],)


def test_mlp_history_matches_epochs():
    inputs, gt = get_xor()
    torch.manual_seed(42)
    model = MLP(mode="random", layer_sizes=[inputs.shape[1], 8, 2], lr=0.5, act="sigmoid")
    model.train(inputs, gt, epochs=1500, tol=0.05, momentum=0.0, plot=False, anim=False)
    assert len(model.history) == model.epoch


def test_mlp_arbitrary_depth_shapes():
    layer_sizes = [2, 8, 6, 3]
    model = MLP(mode="random", layer_sizes=layer_sizes, act="sigmoid")
    assert len(model.weights) == len(layer_sizes) - 1
    assert len(model.bias) == len(layer_sizes) - 1

    inputs = torch.randn(4, 2)
    activations, pre_activations = model._forward(inputs)
    assert len(activations) == len(layer_sizes)
    assert len(pre_activations) == len(layer_sizes) - 1
    assert torch.allclose(activations[-1].sum(dim=-1), torch.ones(4), atol=1e-5)

    # 1D single-point input (used by plot_contour)
    assert model.test(torch.tensor([1.0, 2.0])).shape == ()


def test_mlp_threshold_raises_on_train():
    inputs, gt = get_xor()
    model = MLP(mode="random", layer_sizes=[inputs.shape[1], 4, 2], act="threshold")
    with pytest.raises(ValueError):
        model.train(inputs, gt, plot=False, anim=False)


def test_mlp_invalid_layer_sizes_raises():
    with pytest.raises(ValueError):
        MLP(mode="random", layer_sizes=[2])
    with pytest.raises(ValueError):
        MLP(mode="default", layer_sizes=None)


def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        Perceptron(mode="invalid", length=2, nb_classes=2)
    with pytest.raises(ValueError):
        MLP(mode="invalid", layer_sizes=[2, 2])


def test_invalid_activation_raises():
    with pytest.raises(ValueError):
        MLP(mode="random", layer_sizes=[2, 2], act="invalid")


def test_three_classes_shapes():
    inputs, gt = get_three_classes(n_per_class=10)
    assert inputs.shape == (30, 2)
    assert gt.shape == (30,)


def test_split_dataset():
    n = 100
    inputs = torch.arange(n * 2, dtype=torch.float32).reshape(n, 2)
    gt = torch.arange(n)

    x_train, y_train, x_test, y_test = split_dataset(inputs, gt, split=(0.8, 0.2))
    assert x_train.shape == (80, 2)
    assert y_train.shape == (80,)
    assert x_test.shape == (20, 2)
    assert y_test.shape == (20,)

    combined_gt = torch.cat([y_train, y_test]).sort().values
    assert torch.equal(combined_gt, gt)

    assert torch.equal(x_train[:, 0], y_train.float() * 2)
    assert torch.equal(x_test[:, 0], y_test.float() * 2)

    torch.manual_seed(42)
    x_tr1, y_tr1, x_te1, y_te1 = split_dataset(inputs, gt, split=(0.8, 0.2))

    torch.manual_seed(42)
    x_tr2, y_tr2, x_te2, y_te2 = split_dataset(inputs, gt, split=(0.8, 0.2))

    assert torch.equal(x_tr1, x_tr2)
    assert torch.equal(y_tr1, y_tr2)
    assert torch.equal(x_te1, x_te2)
    assert torch.equal(y_te1, y_te2)


def test_mlp_invalid_optimizer_raises():
    model = MLP(mode="random", layer_sizes=[2, 4, 2], act="relu")
    inputs = torch.randn(6, 2)
    gt = torch.randint(0, 2, (6,))
    with pytest.raises(ValueError, match="Expecting 'SGD'"):
        model.train(inputs, gt, epochs=2, opt_type="Adam")


def test_mlp_default_optimizer_runs():
    model = MLP(mode="random", layer_sizes=[2, 4, 2], act="relu")
    inputs = torch.randn(6, 2)
    gt = torch.randint(0, 2, (6,))
    model.train(inputs, gt, epochs=3, batch_size=2, momentum=0.0)
    assert model.epoch == 3
    assert len(model.history) == 3


def test_mlp_history_matches_epochs_with_minibatch():
    model = MLP(mode="random", layer_sizes=[2, 4, 2], act="tanh")
    inputs = torch.randn(10, 2)
    gt = torch.randint(0, 2, (10,))
    model.train(inputs, gt, epochs=5, batch_size=3, momentum=0.0)
    assert len(model.history) == 5
    assert [entry[2] for entry in model.history] == [0, 1, 2, 3, 4]


def test_mlp_early_stopping_breaks_outer_loop():
    model = MLP(mode="random", layer_sizes=[2, 4, 2], act="relu", lr=0.5)
    inputs = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    gt = torch.tensor([0, 1, 1, 0])
    model.train(inputs, gt, epochs=50, batch_size=2, tol=1e6, momentum=0.0)
    assert len(model.history) == 1
    assert model.epoch == 1

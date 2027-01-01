import pytest
import torch

from src.datasets import get_three_classes, get_xor, split_dataset
from src.optimizers import AdaGrad, Adam, Nesterov, RMSprop, SGD
from src.perceptron import MLP, Perceptron


def test_perceptron_runs():
    inputs, gt = get_three_classes(n_per_class=5)
    p = Perceptron.from_random(inputs.shape[1], 3, lr=0.1)
    p.train(inputs, gt, tol=0.05, plot=False, anim=False)
    assert p.epoch > 0


def test_perceptron_updates_weights():
    inputs, gt = get_three_classes(n_per_class=5)
    torch.manual_seed(42)
    p = Perceptron.from_random(inputs.shape[1], 3, lr=0.1)
    initial_weights = p.weights.clone()
    p.train(inputs, gt, plot=False, anim=False)
    assert not torch.equal(p.weights, initial_weights)


def test_mlp_xor_test_output_shape():
    inputs, gt = get_xor()
    model = MLP.from_random([inputs.shape[1], 3, 3], lr=0.5, act="sigmoid")
    model.train(inputs, gt, epochs=100)
    preds = model.test(inputs)
    assert preds.shape == (inputs.shape[0],)


def test_mlp_solves_xor():
    inputs, gt = get_xor()
    torch.manual_seed(42)
    model = MLP.from_random([inputs.shape[1], 8, 2], lr=0.5, act="sigmoid")
    model.train(inputs, gt, epochs=1500, tol=0.05)
    preds = model.test(inputs)
    assert torch.equal(preds, gt.long())


@pytest.mark.parametrize("act", ["sigmoid", "tanh", "relu"])
def test_mlp_activations_run(act):
    inputs, gt = get_xor()
    torch.manual_seed(42)
    model = MLP.from_random([inputs.shape[1], 4, 2], lr=0.1, act=act)
    model.train(inputs, gt, epochs=100)
    preds = model.test(inputs)
    assert preds.shape == (inputs.shape[0],)


def test_mlp_history_matches_epochs():
    inputs, gt = get_xor()
    torch.manual_seed(42)
    model = MLP.from_random([inputs.shape[1], 8, 2], lr=0.5, act="sigmoid")
    model.train(inputs, gt, epochs=1500, tol=0.05)
    assert len(model.history) == model.epoch


def test_mlp_arbitrary_depth_shapes():
    layer_sizes = [2, 8, 6, 3]
    model = MLP.from_random(layer_sizes, act="sigmoid")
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
    model = MLP.from_random([inputs.shape[1], 4, 2], act="threshold")
    with pytest.raises(ValueError):
        model.train(inputs, gt)


def test_mlp_invalid_layer_sizes_raises():
    with pytest.raises(ValueError):
        MLP.from_random([2])
    with pytest.raises(ValueError):
        MLP.from_default([2])


def test_invalid_activation_raises():
    with pytest.raises(ValueError):
        MLP.from_random([2, 2], act="invalid")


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
    model = MLP.from_random([2, 4, 2], act="relu")
    inputs = torch.randn(6, 2)
    gt = torch.randint(0, 2, (6,))
    with pytest.raises(ValueError, match="Expecting 'AdaGrad' or 'Adam' or 'Nesterov' or 'RMSprop' or 'SGD' but got 'SGD2'"):
        model.train(inputs, gt, epochs=2, opt_type="SGD2")


def test_mlp_default_optimizer_runs():
    model = MLP.from_random([2, 4, 2], act="relu")
    inputs = torch.randn(6, 2)
    gt = torch.randint(0, 2, (6,))
    model.train(inputs, gt, epochs=3, batch_size=2)
    assert model.epoch == 3
    assert len(model.history) == 3


def test_mlp_history_matches_epochs_with_minibatch():
    model = MLP.from_random([2, 4, 2], act="tanh")
    inputs = torch.randn(10, 2)
    gt = torch.randint(0, 2, (10,))
    model.train(inputs, gt, epochs=5, batch_size=3)
    assert len(model.history) == 5
    assert [entry[2] for entry in model.history] == [0, 1, 2, 3, 4]


def test_mlp_early_stopping_breaks_outer_loop():
    model = MLP.from_random([2, 4, 2], act="relu", lr=0.5)
    inputs = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    gt = torch.tensor([0, 1, 1, 0])
    model.train(inputs, gt, epochs=50, batch_size=2, tol=1e6)
    assert len(model.history) == 1
    assert model.epoch == 1


def test_sgd_step_without_momentum():
    opt = SGD(lr=0.1, momentum=0.0)
    theta = torch.tensor([1.0, -2.0])
    grad = torch.tensor([0.5, -1.0])

    new_theta = opt.step(theta, grad)
    expected = theta - 0.1 * grad
    assert torch.allclose(new_theta, expected)


def test_sgd_step_with_momentum():
    opt = SGD(lr=0.1, momentum=0.9)
    theta = torch.tensor([1.0, 2.0])
    grad = torch.tensor([1.0, -1.0])

    # Step 1: v1 = grad
    theta = opt.step(theta, grad)
    assert torch.allclose(opt.velocity, grad)

    # Step 2: v2 = 0.9 * v1 + grad = 1.9 * grad
    expected_v2 = 0.9 * grad + grad
    expected_theta = theta - 0.1 * expected_v2
    theta = opt.step(theta, grad)
    assert torch.allclose(opt.velocity, expected_v2)
    assert torch.allclose(theta, expected_theta)


def test_nesterov_step():
    opt = Nesterov(lr=0.1, momentum=0.9)
    theta = torch.tensor([1.0, -1.0])
    grad = torch.tensor([0.5, 0.5])

    # Step 1: v1 = grad; theta1 = theta - lr * (grad + momentum * v1)
    expected_v1 = grad
    expected_theta1 = theta - 0.1 * (grad + 0.9 * expected_v1)
    theta1 = opt.step(theta, grad)
    assert torch.allclose(opt.velocity, expected_v1)
    assert torch.allclose(theta1, expected_theta1)

    # Step 2: v2 = 0.9 * v1 + grad; theta2 = theta1 - lr * (grad + momentum * v2)
    expected_v2 = 0.9 * expected_v1 + grad
    expected_theta2 = theta1 - 0.1 * (grad + 0.9 * expected_v2)
    theta2 = opt.step(theta1, grad)
    assert torch.allclose(opt.velocity, expected_v2)
    assert torch.allclose(theta2, expected_theta2)


def test_adagrad_step_and_accumulation():
    opt = AdaGrad(lr=0.1, eps=1e-8)
    theta = torch.tensor([2.0, -2.0])
    grad = torch.tensor([3.0, 4.0])

    # Step 1
    expected_sq1 = grad ** 2
    expected_theta1 = theta - 0.1 / (torch.sqrt(expected_sq1) + 1e-8) * grad
    theta1 = opt.step(theta, grad)
    assert torch.allclose(opt.sq_grad, expected_sq1)
    assert torch.allclose(theta1, expected_theta1)

    # Step 2: sq_grad accumulates monotonically
    expected_sq2 = expected_sq1 + grad ** 2
    expected_theta2 = theta1 - 0.1 / (torch.sqrt(expected_sq2) + 1e-8) * grad
    theta2 = opt.step(theta1, grad)
    assert torch.allclose(opt.sq_grad, expected_sq2)
    assert torch.allclose(theta2, expected_theta2)


def test_rmsprop_step():
    opt = RMSprop(lr=0.1, eps=1e-8, alpha=0.9)
    theta = torch.tensor([1.0, -1.0])
    grad = torch.tensor([2.0, -4.0])

    expected_avg = 0.1 * (grad ** 2)
    expected_theta = theta - 0.1 / (torch.sqrt(expected_avg) + 1e-8) * grad
    new_theta = opt.step(theta, grad)

    assert torch.allclose(opt.sq_grad_avg, expected_avg)
    assert torch.allclose(new_theta, expected_theta)


def test_adam_step_bias_correction():
    opt = Adam(lr=0.01, eps=1e-8, beta1=0.9, beta2=0.999)
    theta = torch.tensor([1.0, -2.0])
    grad = torch.tensor([0.5, -0.5])

    new_theta = opt.step(theta, grad)
    assert opt.t == 1

    m = 0.1 * grad
    v = 0.001 * (grad ** 2)
    m_hat = m / (1 - 0.9)
    v_hat = v / (1 - 0.999)
    expected = theta - 0.01 * m_hat / (torch.sqrt(v_hat) + 1e-8)

    assert torch.allclose(opt.m, m)
    assert torch.allclose(opt.v, v)
    assert torch.allclose(new_theta, expected)


@pytest.mark.parametrize("opt_cls", [SGD, Nesterov, AdaGrad, RMSprop, Adam])
def test_optimizer_decreases_quadratic_loss(opt_cls):
    # Minimize f(theta) = 0.5 * sum(theta^2), grad = theta
    opt = opt_cls(lr=0.1)
    theta = torch.tensor([3.0, -4.0])
    initial_loss = 0.5 * (theta ** 2).sum()

    for _ in range(50):
        grad = theta.clone()
        theta = opt.step(theta, grad)

    final_loss = 0.5 * (theta ** 2).sum()
    assert final_loss < initial_loss


@pytest.mark.parametrize("opt_type", ["AdaGrad", "Adam", "Nesterov", "RMSprop", "SGD"])
def test_mlp_all_optimizers_run(opt_type):
    inputs, gt = get_xor()
    torch.manual_seed(42)
    model = MLP.from_random([2, 4, 2], lr=0.1, act="sigmoid")
    model.train(inputs, gt, epochs=5, batch_size=2, opt_type=opt_type)
    assert model.epoch == 5
    assert len(model.history) == 5
    assert not torch.isnan(model.weights[0]).any()

from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F

from src.optimizers import AdaGrad, Adam, Nesterov, RMSprop, SGD
from src.plots import plot_contour, plot_dynamic, plot_static
from torch import Tensor

Activation = Literal["threshold", "sigmoid", "tanh", "relu"]
OptimizerType = Literal["AdaGrad", "Adam", "Nesterov", "RMSprop", "SGD"]


class Perceptron:
    def __init__(
            self,
            weights: Tensor,
            bias: Tensor,
            *,
            lr: float = 1e-1,
            epoch: int = 0,
        ) -> None:
        self.weights = weights
        self.bias = bias
        self.lr = lr
        self.epoch = epoch
        self.history: list[tuple[Tensor, Tensor, int, float]] = []

    @classmethod
    def from_random(
            cls,
            length: int,
            nb_classes: int,
            *,
            lr: float = 1e-1,
            epoch: int = 0,
        ) -> "Perceptron":
        weights = torch.randn(nb_classes, length)
        bias = torch.randn(nb_classes)
        return cls(
            weights,
            bias,
            lr=lr,
            epoch=epoch,
        )

    @classmethod
    def from_default(
            cls,
            length: int,
            nb_classes: int,
            *,
            lr: float = 1e-1,
            epoch: int = 0,
        ) -> "Perceptron":
        weights = torch.ones(nb_classes, length)
        bias = torch.zeros(nb_classes)
        return cls(
            weights,
            bias,
            lr=lr,
            epoch=epoch,
        )

    def train(
            self,
            inputs: Tensor,
            gt: Tensor,
            *,
            epochs: int = 200,
            tol: float | None = None,
            plot: bool = False,
            anim: bool = False,
        ) -> None:
        self.history = []
        gt_one_hot = F.one_hot(
            gt.long(),
            num_classes=self.bias.shape[0],
        ).float()
        for _ in range(epochs):
            if plot:
                plot_static(
                    self,
                    inputs,
                    gt_one_hot,
                )
            output = inputs @ self.weights.T + self.bias
            softmax = torch.softmax(output, dim=1)
            loss = -torch.sum(gt_one_hot * torch.log(softmax + 1e-8) / inputs.shape[0])
            self.history.append((
                self.weights.clone(),
                self.bias.clone(),
                self.epoch,
                loss.item()),
            )
            errors = softmax - gt_one_hot
            if tol is not None and loss.item() <= tol:
                print(f"Converged at epoch {self.epoch}!")
                break
            self.weights = self.weights - self.lr * (errors.T @ inputs)
            self.bias = self.bias - self.lr * errors.sum(dim=0)
            self.epoch += 1
        if anim:
            plot_dynamic(
                self,
                inputs,
                gt_one_hot,
            )


class MLP:
    def __init__(
            self,
            weights: list[Tensor],
            bias: list[Tensor],
            *,
            lr: float = 1e-1,
            act: Activation = "threshold",
            epoch: int = 0,
        ) -> None:
        self.weights = weights
        self.bias = bias
        self.lr = lr
        if act not in {"threshold", "sigmoid", "tanh", "relu"}:
            raise ValueError(f"Expecting 'sigmoid', 'tanh', 'relu', or 'threshold' but got '{act}'")
        self.act: Activation = act
        self.epoch = epoch
        self.history: list[tuple[list[Tensor], list[Tensor], int, float]] = []

    @classmethod
    def from_random(
            cls,
            layer_sizes: Sequence[int],
            *,
            lr: float = 1e-1,
            act: Activation = "threshold",
            epoch: int = 0,
        ) -> "MLP":
        if len(layer_sizes) < 2:
            raise ValueError("Provide layer_sizes with at least 2 entries")
        weights = [torch.randn(out_dim, in_dim)
                   for in_dim, out_dim in zip(layer_sizes[:-1], layer_sizes[1:])]
        bias = [torch.randn(out_dim)
                for out_dim in layer_sizes[1:]]
        return cls(
            weights,
            bias,
            lr=lr,
            act=act,
            epoch=epoch,
        )

    @classmethod
    def from_default(
            cls,
            layer_sizes: Sequence[int],
            *,
            lr: float = 1e-1,
            act: Activation = "threshold",
            epoch: int = 0,
        ) -> "MLP":
        if len(layer_sizes) < 2:
            raise ValueError("Provide layer_sizes with at least 2 entries")
        weights = [torch.ones(out_dim, in_dim)
                   for in_dim, out_dim in zip(layer_sizes[:-1], layer_sizes[1:])]
        bias = [torch.zeros(out_dim)
                for out_dim in layer_sizes[1:]]
        return cls(
            weights,
            bias,
            lr=lr,
            act=act,
            epoch=epoch,
        )
    
    def _activate(
            self,
            output: Tensor,
        ) -> Tensor:
        if self.act == "threshold":
            return torch.where(
                output >= 0,
                torch.tensor(1.0),
                torch.tensor(0.0),
            )
        elif self.act == "sigmoid":
            return 1.0 / (1.0 + torch.exp(-output))
        elif self.act == "tanh":
            return torch.tanh(output)
        elif self.act == "relu":
            return torch.maximum(output, torch.tensor(0.0))
        else:
            raise ValueError(f"Expecting 'sigmoid' or 'tanh' or 'relu' or nothing for 'threshold' but got '{self.act}'")

    def _activate_deriv(
            self,
            output: Tensor,
        ) -> Tensor:
        if self.act == "relu":
            return (output > 0).float()
        elif self.act == "sigmoid":
            s = self._activate(output)
            return s * (1.0 - s)
        elif self.act == "tanh":
            return 1.0 - torch.tanh(output) ** 2
        elif self.act == "threshold":
            raise ValueError("Threshold cannot learn via backprop!")

    def _forward(
            self,
            inputs: Tensor,
        ) -> tuple[list[Tensor], list[Tensor]]:
        a = inputs
        pre_activations = []
        activations = [inputs]
        nb_layers = len(self.weights)
        for i, (w, b) in enumerate(zip(self.weights, self.bias)):
            z = a @ w.T + b
            pre_activations.append(z)
            if i < nb_layers - 1:
                a = self._activate(z)
            else:
                a = torch.softmax(z, dim=-1)
            activations.append(a)
        return activations, pre_activations

    def _backward(
            self,
            pre_activations: list[Tensor],
            activations: list[Tensor],
            delta: Tensor,
        ) -> tuple[list[Tensor], list[Tensor]]:
        nb_samples = activations[0].shape[0]
        nb_layers = len(self.weights)
        dL_on_weights = [None] * nb_layers
        dL_on_biases = [None] * nb_layers
        for i in reversed(range(nb_layers)):
            dL_on_weights[i] = (delta.T @ activations[i]) / nb_samples
            dL_on_biases[i] = torch.mean(delta, dim=0)
            if i > 0:
                delta = (delta @ self.weights[i]) * self._activate_deriv(pre_activations[i - 1])
        return dL_on_weights, dL_on_biases

    def _set_opt(
            self,
            opt_type: OptimizerType = "SGD",
            eps: float = 1e-8,
            momentum: float = 0.0,
            alpha: float = 9e-1,
            beta1: float = 9e-1,
            beta2: float = 9.99e-1,
        ) -> AdaGrad | Adam | Nesterov | RMSprop | SGD:
        if opt_type not in {"AdaGrad", "Adam", "Nesterov", "RMSprop", "SGD"}:
            raise ValueError(f"Expecting 'AdaGrad' or 'Adam' or 'Nesterov' or 'RMSprop' or 'SGD' but got '{opt_type}'")
        elif opt_type == "AdaGrad":
            opt = AdaGrad(
                lr=self.lr,
                eps=eps,
            )
        elif opt_type == "Adam":
            opt = Adam(
                lr=self.lr,
                eps=eps,
                beta1=beta1,
                beta2=beta2,
            )
        elif opt_type == "Nesterov":
            opt = Nesterov(
                lr=self.lr,
                momentum=momentum,
            )
        elif opt_type == "RMSprop":
            opt = RMSprop(
                lr=self.lr,
                eps=eps,
                alpha=alpha,
            )
        elif opt_type == "SGD":
            opt = SGD(
                lr=self.lr,
                momentum=momentum,
            )
        return opt

    def train(
            self,
            inputs: Tensor,
            gt: Tensor,
            *,
            epochs: int = 100,
            batch_size: int | None = 4,
            opt_type: OptimizerType = "SGD",
            momentum: float = 0.0,
            eps: float = 1e-8,
            alpha: float = 9e-1,
            beta1: float = 9e-1,
            beta2: float = 9.99e-1,
            tol: float | None = None,
            plot: bool = False,
            anim: bool = False,
        ) -> None:
        self.history = []
        nb_samples = inputs.shape[0]
        if batch_size is None or batch_size > nb_samples:
            batch_size = nb_samples
        gt_one_hot = F.one_hot(
            gt.long(),
            num_classes=self.bias[-1].shape[0],
        ).float()
        opt_w = [self._set_opt(opt_type=opt_type, eps=eps, momentum=momentum, alpha=alpha, beta1=beta1, beta2=beta2)
                 for _ in self.weights]
        opt_b = [self._set_opt(opt_type=opt_type, eps=eps, momentum=momentum, alpha=alpha, beta1=beta1, beta2=beta2)
                 for _ in self.weights]
        for _ in range(epochs):
            ipt = torch.randperm(nb_samples)
            ipt_shuffle = inputs[ipt]
            gt_shuffle = gt[ipt]
            epoch_loss = 0.0
            for i in range(0, nb_samples, batch_size):
                ipt_batch = ipt_shuffle[i : i + batch_size]
                gt_batch = gt_shuffle[i : i + batch_size]
                gt_one_hot_batch = F.one_hot(
                    gt_batch.long(),
                    num_classes=self.bias[-1].shape[0],
                ).float()
                if plot:
                    plot_contour(
                        self,
                        inputs,
                        gt,
                    )
                activations, pre_activations = self._forward(ipt_batch)
                softmax = activations[-1]
                loss = -torch.sum(gt_one_hot_batch * torch.log(softmax + 1e-8)) / ipt_batch.shape[0]
                epoch_loss += loss.item() * ipt_batch.shape[0]
                delta = softmax - gt_one_hot_batch
                dL_on_weights, dL_on_biases = self._backward(
                    pre_activations,
                    activations,
                    delta,
                )

                for j in range(len(self.weights)):
                    self.weights[j] = opt_w[j].step(
                        self.weights[j],
                        dL_on_weights[j],
                    )
                    self.bias[j] = opt_b[j].step(
                        self.bias[j],
                        dL_on_biases[j],
                    )
            avg_loss = epoch_loss / nb_samples
            self.history.append((
                [w.clone() for w in self.weights],
                [b.clone() for b in self.bias],
                self.epoch,
                avg_loss,
            ))
            self.epoch += 1
            if tol is not None and avg_loss <= tol:
                print(f"Converged at epoch {self.epoch}!")
                break
        if anim:
            plot_dynamic(
                self,
                inputs,
                gt_one_hot,
            )

    def test(
            self,
            inputs: Tensor,
        ) -> Tensor:
        activations, _ = self._forward(inputs)
        return torch.argmax(activations[-1], dim=-1)

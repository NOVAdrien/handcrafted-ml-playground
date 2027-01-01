import torch
from torch import Tensor


class SGD:
    def __init__(
            self,
            *,
            lr: float = 1e-1,
            momentum: float = 0.0,
        ) -> None:
        self.lr = lr
        self.momentum = momentum
        self.velocity: float | Tensor = 0.0

    def step(
            self,
            theta: Tensor,
            grad: Tensor,
        ) -> Tensor:
        self.velocity = self.momentum * self.velocity + grad
        theta_new = theta - self.lr * self.velocity
        return theta_new


class AdaGrad:
    def __init__(
            self,
            *,
            lr: float = 1e-1,
            eps: float = 1e-8,
        ) -> None:
        self.lr = lr
        self.eps = eps
        self.sq_grad: float | Tensor = 0.0

    def step(
            self,
            theta: Tensor,
            grad: Tensor,
        ) -> Tensor:
        self.sq_grad = self.sq_grad + grad ** 2
        theta_new = theta - self.lr / (torch.sqrt(self.sq_grad) + self.eps) * grad
        return theta_new


class RMSprop:
    def __init__(
            self,
            *,
            lr: float = 1e-1,
            eps: float = 1e-8,
            decay_w: float = 9e-1,
        ) -> None:
        self.lr = lr
        self.eps = eps
        self.decay_w = decay_w
        self.sq_grad_avg: float | Tensor = 0.0

    def step(
            self,
            theta: Tensor,
            grad: Tensor,
        ) -> Tensor:
        self.sq_grad_avg = self.decay_w * self.sq_grad_avg + (1 - self.decay_w) * grad ** 2
        theta_new = theta - self.lr / (torch.sqrt(self.sq_grad_avg) + self.eps) * grad
        return theta_new

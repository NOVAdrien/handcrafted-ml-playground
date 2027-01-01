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
        self.sq_grad: Tensor | None = None

    def step(
            self,
            theta: Tensor,
            grad: Tensor,
        ) -> Tensor:
        if self.sq_grad is None:
            self.sq_grad = torch.zeros_like(grad)
        self.sq_grad = self.sq_grad + grad ** 2
        theta_new = theta - self.lr / (torch.sqrt(self.sq_grad) + self.eps) * grad
        return theta_new

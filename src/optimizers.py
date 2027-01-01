import torch
from torch import Tensor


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


class Adam:
    def __init__(
            self,
            *,
            lr: float = 1e-1,
            eps: float = 1e-8,
            beta1: float = 9e-1,
            beta2: float = 9.99e-1,
        ) -> None:
        self.lr = lr
        self.eps = eps
        self.beta1 = beta1
        self.beta2 = beta2
        self.momentum: float | Tensor = 0.0
        self.velocity: float | Tensor = 0.0
        self.t: int = 0

    def step(
            self,
            theta: Tensor,
            grad: Tensor,
        ) -> Tensor:
        self.t += 1
        self.momentum = self.beta1 * self.momentum + (1 - self.beta1) * grad
        self.velocity = self.beta2 * self.velocity + (1 - self.beta2) * (grad ** 2)
        m_hat = self.momentum / (1 - self.beta1 ** self.t)
        v_hat = self.velocity / (1 - self.beta2 ** self.t)
        theta_new = theta - self.lr * m_hat / (torch.sqrt(v_hat) + self.eps)
        return theta_new


class Nesterov:
    def __init__(
            self,
            *,
            lr: float = 1e-1,
            momentum: float = 9e-1, # or decay_w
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
        theta_new = theta - self.lr * (grad + self.momentum * self.velocity)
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

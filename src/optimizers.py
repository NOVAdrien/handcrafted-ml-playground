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

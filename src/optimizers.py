class SGD:
    def __init__(self, lr=1e-1, momentum=None):
        self.lr = lr
        self.momentum = momentum
        self.velocity = 0.0

    def step(self, theta, grad):
        self.velocity = self.momentum * self.velocity + grad
        theta_new = theta - self.lr * self.velocity
        return theta_new

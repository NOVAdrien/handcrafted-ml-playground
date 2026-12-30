class SGD():
    def __init__(self, lr=1e-1):
        self.lr = lr

    def step(self, theta, grad):
        theta_new = theta - self.lr * grad
        return theta_new
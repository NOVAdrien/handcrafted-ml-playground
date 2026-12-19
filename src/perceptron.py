import torch
from src.plots import plot_static, plot_dynamic

class Perceptron:
    def __init__(self, weights=None, type="default", length=0, bias=0.0, lr=1e-1, act="threshold", epoch=0):
        if type == "custom": self.weights = weights
        elif type == "random": self.weights = torch.rand(length)
        elif type == "default": self.weights = torch.tensor([1.0, 2.0])
        else: raise ValueError(f"Expecting 'custom' or 'random' or nothing for 'default' but got '{type}'")
        self.bias = bias
        self.lr = lr
        if act not in {"threshold", "sigmoid", "tanh"}: raise ValueError(f"Expecting 'sigmoid' or 'tanh' or nothing for 'threshold' but got '{self.act}'")
        else: self.act = act
        self.epoch = epoch
        self.history = [(self.weights.clone(), self.bias, self.epoch)]
        print("Perceptron's weights: ", self.weights)
        print("Perceptron's bias: ", self.bias)
        print("Perceptron's etha: ", self.lr)
        pass

    def _activate(self, output):
        if self.act == "threshold": return 1.0 if output>=0 else 0.0
        elif self.act == "sigmoid": return 1.0/(1.0 + torch.exp(output))
        elif self.act == "tanh": return torch.tanh(output)
        else: raise ValueError(f"Expecting 'sigmoid' or 'tanh' or nothing for 'threshold' but got '{self.act}'")

    def forward(self, input, gt, plot=False, anim=False):
        errors = torch.zeros(input.shape[0])
        for _ in range(200):
            print(f"# === Epoch {self.epoch} === #")
            if plot: plot_static(self, input, gt)
            for ipt in range(input.shape[0]):
                output = torch.sum(input[ipt]*self.weights) + self.bias
                activation = self._activate(output)
                errors[ipt] = gt[ipt] - activation
                print(f"Output = {output}, Activation = {activation}, Error = {errors[ipt]}")

            mean_error = torch.mean(abs(errors))
            if mean_error <= 0.05:
                print("Converged!")
                break

            self.weights = self.weights + self.lr*(errors@input)
            self.bias = self.bias + self.lr*(torch.ones(input.shape[0]).float()@errors)
            print("New weights = ", self.weights)
            print("New bias = ", self.bias)
            self.history.append((self.weights.clone(), self.bias.item(), self.epoch))
            self.epoch+=1
        if anim: plot_dynamic(self, input, gt)
        pass
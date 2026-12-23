import torch
import torch.nn.functional as F

from src.plots import plot_static, plot_dynamic


class Perceptron:
    def __init__(self, mode="default", weights=None, bias=None, length=0, n_classes=None, lr=1e-1, epoch=0):
        if mode == "custom":
            self.weights = weights
            self.bias = bias
        elif mode == "random":
            self.weights = torch.randn(n_classes, length)
            self.bias = torch.randn(n_classes)
        elif mode == "default":
            self.weights = torch.ones(n_classes, length)
            self.bias = torch.zeros(n_classes)
        else:
            raise ValueError(f"Expecting 'custom' or 'random' or nothing for 'default' but got '{mode}'")
        self.lr = lr
        self.epoch = epoch
        self.history = []

    def train(self, inputs, gt, tol=None, tol_mode=None, plot=False, anim=False):
        self.history = [(self.weights, self.bias, self.epoch)]
        gt_one_hot = F.one_hot(gt.long(), num_classes=self.bias.shape[0]).float()
        for _ in range(200):
            print(f"# === Epoch {self.epoch} === #")
            if plot:
                plot_static(self, inputs, gt_one_hot)
            output = inputs @ self.weights.T + self.bias
            softmax = torch.softmax(output, dim=1)
            pred_class = torch.argmax(softmax, dim=1)
            errors = softmax - gt_one_hot
            if tol is not None and tol_mode is not None:
                if tol_mode == "mean" and torch.mean(abs(errors)) <= tol:
                    print("Converged!")
                    break
                elif tol_mode == "max" and torch.max(abs(errors)) <= tol:
                    print("Converged!")
                    break
            self.weights = self.weights - self.lr * (errors.T @ inputs)
            self.bias = self.bias - self.lr * errors.sum(dim=0)
            self.epoch += 1
            self.history.append((self.weights.clone(), self.bias.clone(), self.epoch))
        if anim:
            plot_dynamic(self, inputs, gt_one_hot)


class MLP:
    def __init__(self, mode="default", weights=None, bias=None, length=0, n_classes=None, lr=1e-1, act="threshold", epoch=0):
        if mode == "custom":
            self.weights = weights
            self.bias = bias
        elif mode == "random":
            self.weights = [torch.randn(n_classes, length), torch.randn(n_classes, n_classes)]
            self.bias = [torch.randn(n_classes), torch.randn(n_classes)]
        elif mode == "default":
            self.weights = [torch.ones(n_classes, length), torch.ones(n_classes, n_classes)]
            self.bias = [torch.zeros(n_classes), torch.zeros(n_classes)]
        else:
            raise ValueError(f"Expecting 'custom' or 'random' or nothing for 'default' but got '{mode}'")
        self.lr = lr
        if act not in {"threshold", "sigmoid", "tanh", "relu"}:
            raise ValueError(f"Expecting 'sigmoid' or 'tanh' or 'relu' or nothing for 'threshold' but got '{act}'")
        self.act = act
        self.epoch = epoch
        self.history = []

    def _activate(self, output):
        if self.act == "threshold":
            return torch.where(output >= 0, torch.tensor(1.0), torch.tensor(0.0))
        elif self.act == "sigmoid":
            return 1.0 / (1.0 + torch.exp(-output))
        elif self.act == "tanh":
            return torch.tanh(output)
        elif self.act == "relu":
            return torch.maximum(output, torch.tensor(0.0))
        else:
            raise ValueError(f"Expecting 'sigmoid' or 'tanh' or 'relu' or nothing for 'threshold' but got '{self.act}'")

    def _activate_deriv(self, output):
        if self.act == "relu":
            return (output > 0).float()
        elif self.act == "sigmoid":
            s = self._activate(output)
            return s * (1.0 - s)
        elif self.act == "tanh":
            return 1.0 - torch.tanh(output) ** 2
        elif self.act == "threshold":
            raise ValueError("Threshold cannot learn via backprop!")

    def train(self, inputs, gt, tol=None, tol_mode=None, plot=False, anim=False):
        self.history = [(
            [w.clone() for w in self.weights],
            [b.clone() for b in self.bias],
            self.epoch
        )]
        gt_one_hot = F.one_hot(gt.long(), num_classes=self.bias[-1].shape[0]).float()
        for _ in range(500):
            if plot:
                plot_static(self, inputs, gt_one_hot)
            output1 = inputs @ self.weights[0].T + self.bias[0]
            activation = self._activate(output1)
            output2 = activation @ self.weights[1].T + self.bias[1]
            softmax = torch.softmax(output2, dim=1)
            errors = softmax - gt_one_hot
            if tol is not None and tol_mode is not None:
                if tol_mode == "mean" and torch.mean(abs(errors)) <= tol:
                    print("Converged!")
                    break
                elif tol_mode == "max" and torch.max(abs(errors)) <= tol:
                    print("Converged!")
                    break

            dL_on_output2 = errors
            dL_on_weight2 = (dL_on_output2.T @ activation) / inputs.shape[0]
            dL_on_bias2 = torch.mean(dL_on_output2, dim=0)

            dL_on_activation = dL_on_output2 @ self.weights[1]
            dL_on_output1 = dL_on_activation * self._activate_deriv(output1)
            dL_on_weight1 = (dL_on_output1.T @ inputs) / inputs.shape[0]
            dL_on_bias1 = torch.mean(dL_on_output1, dim=0)

            self.weights[1] = self.weights[1] - self.lr * dL_on_weight2
            self.bias[1] = self.bias[1] - self.lr * dL_on_bias2
            self.weights[0] = self.weights[0] - self.lr * dL_on_weight1
            self.bias[0] = self.bias[0] - self.lr * dL_on_bias1
            self.epoch += 1
            self.history.append((
                [w.clone() for w in self.weights],
                [b.clone() for b in self.bias],
                self.epoch
            ))
        if anim:
            plot_dynamic(self, inputs, gt_one_hot)

    def test(self, inputs):
        output1 = inputs @ self.weights[0].T + self.bias[0]
        activation = self._activate(output1)
        output2 = activation @ self.weights[1].T + self.bias[1]
        softmax = torch.softmax(output2, dim=-1)
        pred_class = torch.argmax(softmax, dim=-1)
        return pred_class

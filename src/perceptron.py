import torch
from src.plots import plot_static, plot_dynamic
import torch.nn.functional as F

class Perceptron:
    def __init__(self, type="default", weights=None, bias=None, length=0, n_classes=None, lr=1e-1, act="threshold", epoch=0):
        if type == "custom":
            self.weights = weights
            self.bias = bias
        elif type == "random":
            self.weights = torch.randn(n_classes, length)
            self.bias = torch.randn(n_classes)
        elif type == "default":
            self.weights = torch.ones(n_classes, length)
            self.bias = torch.zeros(n_classes)
        else: raise ValueError(f"Expecting 'custom' or 'random' or nothing for 'default' but got '{type}'")
        self.lr = lr
        if act not in {"threshold", "sigmoid", "tanh", "relu"}: raise ValueError(f"Expecting 'sigmoid' or 'tanh' or 'relu' or nothing for 'threshold' but got '{act}'")
        self.act = act
        self.epoch = epoch
        self.history = []
        print("Perceptron's weights: ", self.weights)
        print("Perceptron's bias: ", self.bias)
        print("Perceptron's etha: ", self.lr)
        pass

    def _activate(self, output):
        if self.act == "threshold": return torch.where(output >= 0, torch.tensor(1.0), torch.tensor(0.0))
        elif self.act == "sigmoid": return 1.0/(1.0 + torch.exp(-output))
        elif self.act == "tanh": return torch.tanh(output)
        elif self.act == "relu": return torch.maximum(output, torch.tensor(0.0))
        else: raise ValueError(f"Expecting 'sigmoid' or 'tanh' or 'relu' or nothing for 'threshold' but got '{self.act}'")

    def forward(self, input, gt, tol=None, tol_type=None, plot=False, anim=False):
        self.history = [(self.weights, self.bias, self.epoch)]
        gt_one_hot = F.one_hot(gt.long(), num_classes=self.bias.shape[0]).float()
        # print(f"GT one-hot encoding =", gt_one_hot)
        for _ in range(200):
            print(f"# === Epoch {self.epoch} === #")
            if plot: plot_static(self, input, gt_one_hot)
            output = input@self.weights.T + self.bias
            # print("Output = ", output)
            # activation = self._activate(output)
            # print("Activation = ", activation)
            # errors = gt - activation
            # print(f"Errors =", errors)

            softmax = torch.softmax(output, dim=1)
            # print("Softmax =", softmax)
            pred_class = torch.argmax(softmax, dim=1)
            # print("Prediction class =", pred_class)
            errors = gt_one_hot - softmax
            print(f"Errors =", errors)

            if tol is not None and tol_type is not None:
                if tol_type == "mean" and torch.mean(abs(errors)) <= tol:
                    print("Converged!")
                    break
                elif tol_type == "max" and torch.max(abs(errors)) <= tol:
                    print("Converged!")
                    break

            self.weights = self.weights + self.lr*(errors.T@input)
            self.bias = self.bias + self.lr*(torch.ones(input.shape[0]).float()@errors)
            # print("New weights = ", self.weights)
            # print("New bias = ", self.bias)
            self.history.append((self.weights.clone(), self.bias.clone(), self.epoch))
            self.epoch+=1
        if anim: plot_dynamic(self, input, gt_one_hot)
        pass

class MLP:
    def __init__(self, type="default", weights=[], bias=[], length=0, n_classes=None, lr=1e-1, act="threshold", epoch=0):
        if type == "custom":
            self.weights = weights
            self.bias = bias
        elif type == "random":
            self.weights = [torch.randn(n_classes, length), torch.randn(n_classes, n_classes)]
            self.bias = [torch.randn(n_classes), torch.randn(n_classes)]
        elif type == "default":
            self.weights = [torch.ones(n_classes, length), torch.ones(n_classes, n_classes)]
            self.bias = [torch.zeros(n_classes), torch.zeros(n_classes)]
        else: raise ValueError(f"Expecting 'custom' or 'random' or nothing for 'default' but got '{type}'")
        self.lr = lr
        if act not in {"threshold", "sigmoid", "tanh", "relu"}: raise ValueError(f"Expecting 'sigmoid' or 'tanh' or 'relu' or nothing for 'threshold' but got '{act}'")
        self.act = act
        self.epoch = epoch
        self.history = []
        print("Perceptron's weights: ", self.weights)
        print("Perceptron's bias: ", self.bias)
        print("Perceptron's etha: ", self.lr)
        pass

    def _activate(self, output):
        if self.act == "threshold": return torch.where(output >= 0, torch.tensor(1.0), torch.tensor(0.0))
        elif self.act == "sigmoid": return 1.0/(1.0 + torch.exp(-output))
        elif self.act == "tanh": return torch.tanh(output)
        elif self.act == "relu": return torch.maximum(output, torch.tensor(0.0))
        else: raise ValueError(f"Expecting 'sigmoid' or 'tanh' or 'relu' or nothing for 'threshold' but got '{self.act}'")

    def _activate_deriv(self, output):
        if self.act == "relu":
            return (output > 0)
        elif self.act == "sigmoid":
            s = self._activate(output)
            return s * (1.0 - s)
        elif self.act == "tanh":
            return 1.0 - torch.tanh(output) ** 2
        elif self.act == "threshold":
            raise ValueError("Threshold cannot learn via backprop!")

    def train(self, input, gt, tol=None, tol_type=None, plot=False, anim=False):
        self.history = [(
            [w.clone() for w in self.weights],
            [b.clone() for b in self.bias],
            self.epoch
        )]
        gt_one_hot = F.one_hot(gt.long(), num_classes=self.bias[0].shape[0]).float()
        # print(f"GT one-hot encoding =", gt_one_hot)
        for _ in range(500):
            print(f"# === Epoch {self.epoch} === #")
            if plot: plot_static(self, input, gt_one_hot)
            output1 = input@self.weights[0].T + self.bias[0]
            # print("Output1 = ", output1)
            activation = self._activate(output1)
            # print("Activation = ", activation)
            # errors = gt - activation
            # print(f"Errors =", errors)
            output2 = activation@self.weights[1].T + self.bias[1]
            # print("Output2 = ", output2)

            softmax = torch.softmax(output2, dim=1)
            # print("Softmax =", softmax)
            pred_class = torch.argmax(softmax, dim=1)
            # print("Prediction class =", pred_class)
            errors = softmax - gt_one_hot
            # print(f"Errors =", errors)

            if tol is not None and tol_type is not None:
                if tol_type == "mean" and torch.mean(abs(errors)) <= tol:
                    print("Converged!")
                    break
                elif tol_type == "max" and torch.max(abs(errors)) <= tol:
                    print("Converged!")
                    break

            dL_on_output2 = errors
            dL_on_weight2 = (dL_on_output2.T@activation)/input.shape[0]
            dL_on_bias2 = torch.mean(dL_on_output2, dim=0)

            dL_on_activation = dL_on_output2@self.weights[1]
            dL_on_output1 = dL_on_activation*self._activate_deriv(output1)
            dL_on_weight1 = (dL_on_output1.T@input)/input.shape[0]
            dL_on_bias1 = torch.mean(dL_on_output1, dim=0)

            self.weights[1] = self.weights[1] - self.lr*dL_on_weight2
            self.bias[1] = self.bias[1] - self.lr*dL_on_bias2
            self.weights[0] = self.weights[0] - self.lr*dL_on_weight1
            self.bias[0] = self.bias[0] - self.lr*dL_on_bias1
            # print("New weights = ", self.weights)
            # print("New bias = ", self.bias)
            self.history.append((
                [w.clone() for w in self.weights],
                [b.clone() for b in self.bias],
                self.epoch
            ))
            self.epoch+=1
        if anim: plot_dynamic(self, input, gt_one_hot)
        pass

    def test(self, input):
        output1 = input@self.weights[0].T + self.bias[0]
        # print("Output1 = ", output1)
        activation = self._activate(output1)
        # print("Activation = ", activation)
        # errors = gt - activation
        # print(f"Errors =", errors)
        output2 = activation@self.weights[1].T + self.bias[1]
        # print("Output2 = ", output2)

        softmax = torch.softmax(output2, dim=0)
        # print("Softmax =", softmax)
        pred_class = torch.argmax(softmax, dim=0)
        # print("Prediction class =", pred_class)

        return pred_class
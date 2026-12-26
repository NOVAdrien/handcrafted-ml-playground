import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import HTML, display


def _draw_frontiers(ax, inputs, gt, weights, bias, epoch, xlim=(0, 4), ylim=(0, 4)):
    n_perceptrons = weights.shape[0]
    x = np.linspace(xlim[0], xlim[1], 100)
    colors = plt.cm.tab10.colors
    for k in range(n_perceptrons):
        w0, w1 = weights[k,0].item(), weights[k,1].item()
        b = bias[k].item()
        y = (-b - x * w0)/(w1 + 1e-8)
        ax.plot(x, y, color=colors[k], linewidth=2, label=f"P{k} frontier: {-w0 / (w1 + 1e-8):.2f}x + {-b / (w1 + 1e-8):.2f}")
        if n_perceptrons == 1:
            if w1 > 0:
                ax.fill_between(x, ylim[0], y, color="skyblue", label="Class A")
                ax.fill_between(x, y, ylim[1], color="yellow", label="Class B")
            else:
                ax.fill_between(x, y, ylim[1], color="skyblue", label="Class A")
                ax.fill_between(x, ylim[0], y, color="yellow", label="Class B")
    if n_perceptrons == 1:
        c_neg = inputs[gt[:, 0] <= 0.0]
        c_pos = inputs[gt[:, 0] > 0.0]
        if len(c_neg) > 0:
            ax.scatter(c_neg[:, 0], c_neg[:, 1], color="blue", marker="o", label="GT A")
        if len(c_pos) > 0:
            ax.scatter(c_pos[:, 0], c_pos[:, 1], color="orange", marker="+", label="GT B")
    else:
        markers = ["o", "+", "s", "D", "P"]
        for k in range(n_perceptrons):
            pts = inputs[gt[:, k] == 1.0]
            if len(pts) > 0:
                ax.scatter(pts[:, 0], pts[:, 1], color=colors[k % len(colors)], marker=markers[k % len(markers)], label=f"GT Class {k}")
    ax.set(xlim=xlim, ylim=ylim, xlabel="x1", ylabel="x2", title=f"Perceptron frontier (Epoch {epoch})")
    ax.legend(loc="upper right")


def plot_static(p, inputs, gt, xlim=(0, 4), ylim=(0, 4)):
    fig, ax = plt.subplots()
    _draw_frontiers(ax, inputs, gt, p.weights, p.bias, p.epoch, xlim, ylim)
    plt.show()


def plot_dynamic(p, inputs, gt, interval=300, xlim=(0, 4), ylim=(0, 4)):
    fig, ax = plt.subplots()

    def update(frame):
        ax.clear()
        w, b, ep, l = p.history[frame]
        if isinstance(w, (list, tuple)):
            w_layer, b_layer = w[0], b[0]
        else:
            w_layer, b_layer = w, b
        _draw_frontiers(ax, inputs, gt, w_layer, b_layer, ep, xlim, ylim)

    ani = animation.FuncAnimation(fig=fig, func=update, frames=len(p.history), interval=interval)
    plt.close(fig)
    display(HTML(ani.to_jshtml()))


def plot_contour(p, inputs, gt):
    xx = np.linspace(0, 4, 401)
    yy = np.linspace(0, 4, 401)
    cls = np.zeros((401, 401))
    for x in range(xx.shape[0]):
        for y in range(yy.shape[0]):
            ci = p.test(inputs=torch.tensor([xx[x], yy[y]], dtype=torch.float32))
            cls[y, x] = ci
    plt.contourf(xx, yy, cls)
    pts = inputs.numpy()
    gt_np = gt.numpy()
    for k in np.unique(gt_np):
        mask = gt_np == k
        plt.scatter(pts[mask, 0], pts[mask, 1], label=f"GT Class {k}")
    plt.xlim(0, 4)
    plt.ylim(0, 4)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("MLP Decision Boundary")
    plt.legend(loc="upper right")
    plt.show()

def plot_loss(p):
    epochs = []
    losses = []
    for step in range(len(p.history)):
        _, _, ep, l = p.history[step]
        if l is None:
            continue
        epochs.append(ep)
        losses.append(l.item() if isinstance(l, torch.Tensor) else float(l))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, losses, color="tab:blue", linewidth=2, label="CCE Loss")
    ax.scatter(
        epochs[-1],
        losses[-1],
        color="tab:red",
        zorder=5,
        label=f"Final: {losses[-1]:.4f} (Epoch {epochs[-1]})",
    )

    ax.set(
        xlabel="Epoch",
        ylabel="Loss",
        title=f"Training Loss (CCE) (lr={p.lr})",
        xlim=(epochs[0], epochs[-1]) if len(epochs) > 1 else None,
        ylim=(0, max(losses) * 1.1),
    )
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()
    pass
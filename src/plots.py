import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as animation
from IPython.display import HTML

def _draw_frontiers(ax, input_data, gt, weights, bias, epoch, xlim=(0, 4), ylim=(0, 4)):
    n_perceptrons = weights.shape[0]
    x = np.linspace(xlim[0], xlim[1], 100)
    colors = plt.cm.tab10.colors

    for k in range(n_perceptrons):
        w0, w1 = weights[k,0].item(), weights[k,1].item()
        b = bias[k].item()
        y = (-b - x*w0)/(w1 + 1e-8)

        ax.plot(x, y, color=colors[k], linewidth=2, label=f"P{k} frontier: {-w0/(w1 + 1e-8):.2f}x + {-b/(w1 + 1e-8):.2f}")
        if n_perceptrons == 1:
            if w1 > 0:
                ax.fill_between(x, ylim[0], y, color="skyblue", label="Class A")
                ax.fill_between(x, y, ylim[1], color="yellow", label="Class B")
            else:
                ax.fill_between(x, y, ylim[1], color="skyblue", label="Class A")
                ax.fill_between(x, ylim[0], y, color="yellow", label="Class B")

    if n_perceptrons == 1:
        c_neg = input_data[gt[:,0] <= 0.0]
        c_pos = input_data[gt[:,0] > 0.0]
        if len(c_neg) > 0:
            ax.scatter(c_neg[:,0], c_neg[:,1], color="blue", marker="o", label="GT A")
        if len(c_pos) > 0:
            ax.scatter(c_pos[:,0], c_pos[:,1], color="orange", marker="+", label="GT B")
    else:
        markers = ["o", "+", "s", "D", "P"]
        for k in range(n_perceptrons):
            pts = input_data[gt[:,k] == 1.0]
            if len(pts) > 0:
                ax.scatter(pts[:, 0], pts[:, 1], color=colors[k % len(colors)], marker=markers[k % len(markers)], label=f"GT Class {k}")
    ax.set(xlim=xlim, ylim=ylim, xlabel="x1", ylabel="x2", title=f"Perceptron frontier (Epoch {epoch})")
    ax.legend(loc="upper right")

def plot_static(p, input_data, gt, xlim=(0, 4), ylim=(0, 4)):
    fig, ax = plt.subplots()
    _draw_frontiers(ax, input_data, gt, p.weights, p.bias, p.epoch, xlim, ylim)
    plt.show()
    pass

def plot_dynamic(p, input_data, gt, interval=300, xlim=(0, 4), ylim=(0, 4)):
    fig, ax = plt.subplots()

    def update(frame):
        ax.clear()
        w, b, ep = p.history[frame]
        if isinstance(w, (list, tuple)):
            w_layer, b_layer = w[0], b[0]
        else:
            w_layer, b_layer = w, b
        _draw_frontiers(ax, input_data, gt, w_layer, b_layer, ep, xlim, ylim)

    ani = animation.FuncAnimation(fig=fig, func=update, frames=len(p.history), interval=interval)
    plt.close(fig)
    display(HTML(ani.to_jshtml()))

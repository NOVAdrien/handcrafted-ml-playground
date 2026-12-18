import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as animation
from IPython.display import HTML

def plot_static(p, input, gt):
    w0, w1 = p.weights[0].item(), p.weights[1].item()
    x = [i for i in range(11)]
    y = [(-p.bias - i*w0)/w1 for i in range(11)]

    plt.title(f"Perceptron frontier (Epoch {p.epoch})")
    plt.plot(x, y, label = f"Frontier : {-w0/w1:.4f}x + {(-p.bias)/w1:.4f}", color="green")
    plt.xlim([0,4])
    plt.ylim([0,4])
    plt.xlabel("x1")
    plt.ylabel("x2")
    if w1 > 0:
        plt.fill_between(x, 0, y, color="skyblue", label="Class A")
        plt.fill_between(x, y, 5, color="yellow", label="Class B")
    else:
        plt.fill_between(x, y, 5, color="skyblue", label="Class A")
        plt.fill_between(x, 0, y, color="yellow", label="Class B")
    c_neg = input[gt == 0.0]
    c_pos = input[gt == 1.0]
    plt.scatter(c_neg[:, 0], c_neg[:, 1], color="blue", marker="o", label="GT A")
    plt.scatter(c_pos[:, 0], c_pos[:, 1], color="orange", marker="+", label="GT B")
    plt.legend()
    plt.show()
    pass

def plot_dynamic(p, input, gt):
    fig, ax = plt.subplots()
    x = np.linspace(0, 4, 100)
    c_neg = input[gt == 0.0]
    c_pos = input[gt == 1.0]

    def update(frame):
        ax.clear()
        w, b, ep = p.history[frame]
        w0, w1 = w[0].item(), w[1].item()
        y = (-b - x * w0) / w1

        ax.plot(x, y, label=f"Frontier : {-w0/w1:.4f}x + {-b/w1:.4f}", color="green")
        if w1 > 0:
            ax.fill_between(x, 0, y, color="skyblue", label="Class A")
            ax.fill_between(x, y, 5, color="yellow", label="Class B")
        else:
            ax.fill_between(x, y, 5, color="skyblue", label="Class A")
            ax.fill_between(x, 0, y, color="yellow", label="Class B")
        ax.scatter(c_neg[:, 0], c_neg[:, 1], color="blue", marker="o", label="GT A")
        ax.scatter(c_pos[:, 0], c_pos[:, 1], color="orange", marker="^", label="GT B")
        ax.set(xlim=(0, 4), ylim=(0, 4), xlabel="x1", ylabel="x2", title=f"Perceptron frontier (Epoch {ep})")
        ax.legend(loc="upper right")

    ani = animation.FuncAnimation(fig=fig, func=update, frames=len(p.history), interval=300)
    plt.close(fig)
    display(HTML(ani.to_jshtml()))
    pass
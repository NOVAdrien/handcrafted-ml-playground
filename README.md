# handcrafted-ml-playground
In this repository, I'll be exploring different ML models, building them myself by hand, and trying to understand how more complex models work.

## What's inside
* **Models (`src/perceptron.py`)**
  * ```Perceptron```: multi-class perceptron trained with softmax and gradient descent
  * `MLP`: 2-layer neural network with configurable activation functions (`threshold`, `sigmoid`, `tanh`, `relu`) and manual backpropagation
* **Datasets (`src/datasets.py`)**: single point, XOR, and three-class synthetic datasets
* **Plots (`src/plots.py`)**: static frontiers, animated training frontiers, and 2D contour plots
* **Notebook (`main.ipynb`)**: experiments and visualizations
* **Tests (`tests/test_models.py`)**: basic `pytest` suite run automatically via GitHub Actions CI

## My environment
I'm coding on Windows OS under WSL (Windows Subsystem for Linux), using VS Code with a Linux terminal.

## Getting Started

### Create the virtual environment
Run in your Linux terminal:
```bash
python3 -m venv .hmlp
```

You should see the `.hmlp` folder when running `ls -al`.

### Activate the virtual environment
```bash
source ./.hmlp/bin/activate
```

Your prompt should now start with `(.hmlp)`.

### Install dependencies
```bash
pip install -r requirements.txt
```

## Running tests
With the virtual environment activated:
```bash
python -m pytest -v
```
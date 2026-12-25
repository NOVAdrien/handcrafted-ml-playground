# Handcrafted ML playground

<p align="left">
  <img src="https://github.com/NOVAdrien/handcrafted-ml-playground/actions/workflows/ci.yml/badge.svg" alt="CI"/>
  <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue" alt="Python"/>
  <img src="https://img.shields.io/badge/license-MIT-lightgrey.svg" alt="License"/>
</p>

Exploring ML, DL, and LLMs by building them from scratch in PyTorch.

<div align="center">
  <img src="assets/handcrafted_ml_playground.png" alt="Handcrafted ML Playground" width="100%"/>
</div>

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
I'm coding on Windows OS under WSL (Windows Subsystem for Linux), using VS Code with a Linux terminal. Libraries are stored in a virtual environment `.hmlp`.

## Getting Started

### Create the virtual environment
```bash
python3 -m venv .hmlp
```

### Activate the virtual environment
```bash
source ./.hmlp/bin/activate
```

### Install dependencies
```bash
pip install -r requirements.txt
```

## Running tests
```bash
python -m pytest -v
```
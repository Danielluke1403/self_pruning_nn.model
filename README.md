# Self-Pruning Neural Network (CIFAR-10)

## Overview

This project implements a **self-pruning neural network** that learns to remove its own unnecessary connections during training.
Instead of pruning after training, the model uses **learnable gates** to dynamically suppress less important weights.

---

## Key Idea

Each weight is associated with a **gate parameter**:

* Gate values are obtained using a **sigmoid function**
* Effective weight = **weight × gate**
* If a gate approaches 0 → the connection is effectively pruned

To encourage sparsity, an **L1 regularization term** is added to the loss.
The L1 norm of the gate values is the sum of absolute values. Since gates are positive (sigmoid output), it's simply the sum. The gradient of |x| is ±1 (except at 0). This constant gradient pushes all values toward zero uniformly. In contrast, L2 (sum of squares) gives a gradient proportional to the value, so small values receive very little push. Therefore, L1 creates a stronger incentive for gates to become exactly zero, leading to a sparse network.
---

## Loss Function

Total Loss is defined as:

Total Loss = CrossEntropyLoss + λ × SparsityLoss

Where:

* **CrossEntropyLoss** → ensures classification performance
* **SparsityLoss (L1)** → sum of all gate values
* **λ (lambda)** → controls the tradeoff between accuracy and sparsity

---

## Model Architecture

A simple Multi-Layer Perceptron (MLP) was used:

* Input: 32×32×3 images (CIFAR-10) =3072
* Layers:

  * 3072 → 1024 → 512 → 10
* Activation: ReLU
* Custom Layer: `PrunableLinear`

---

## Training Details

* Dataset: CIFAR-10
* Optimizer: Adam
* Loss: CrossEntropy + L1 sparsity penalty
* Epochs: 20
* Batch size: 64

---

## Results

| Lambda | Accuracy | Sparsity |
| ------ | -------- | -------- |
| 5e-5   | 57.46%   | 76.80%   |
| 1e-4   | 57.72%   | 89.73%   |
| 5e-4   | 55.66%   | 99.46%   |
The histogram shows a large spike near 0 and another cluster away from 0, confirming successful pruning.
Increasing λ increases sparsity but decreases accuracy. The choice of λ depends on the desired balance.
---

## Key Observations

* Increasing **λ** leads to higher sparsity.
* Moderate sparsity improves generalization by removing redundant connections.
* Extremely high sparsity reduces accuracy due to excessive pruning.
* Best tradeoff observed at **λ = 1e-4**, achieving ~90% sparsity with minimal accuracy loss.

---

## Gate Distribution

The histogram below shows the distribution of gate values after training:

![Gate Histogram](gate_histogram.png)

* Large spike near 0 → successful pruning
* Remaining values → important connections
The histogram shows a large spike near 0 and another cluster away from 0, confirming successful pruning.
---

## How to Run

1. Install dependencies:

```
pip install torch torchvision matplotlib
```

2. Run the notebook or script:

```
python your_script.py
```

---

## Repository Structure

```
.
├── notebook.ipynb
├── model.py (or script)
├── gate_histogram.png
├── README.md
```

---

## Conclusion

This project demonstrates that neural networks can learn to prune themselves during training using sparsity regularization.
The approach achieves a strong balance between model efficiency and performance, making it suitable for deployment in resource-constrained environments.

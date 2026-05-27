# MNIST Digit Classifier — Neural Network from Scratch

A 2-layer neural network built using **only NumPy** — no PyTorch, no TensorFlow, no deep learning frameworks.  
Trained on the MNIST dataset. Achieves **97.66% accuracy** on 14,000 test samples.

---

## Why this project

Most people use frameworks without understanding what's happening inside.  
This project implements every component manually:

- Forward pass (matrix multiplications, activations)
- Backpropagation (chain rule, gradient derivations)
- Mini-batch gradient descent
- Softmax + Cross-entropy loss

If you can build it from scratch, you actually understand it.

---

## Architecture

```
Input (784) → Hidden Layer (128, ReLU) → Output (10, Softmax)
```

| Layer | Size | Activation |
|---|---|---|
| Input | 784 | — |
| Hidden | 128 | ReLU |
| Output | 10 | Softmax |

- **Input:** 28×28 grayscale images flattened to 784 pixels, normalized to [0, 1]
- **Hidden:** 128 neurons with ReLU activation
- **Output:** 10 neurons with Softmax — one probability per digit class (0–9)

---

## Results

| Metric | Value |
|---|---|
| Test Accuracy | **97.66%** |
| Final Training Loss | 0.0014 |
| Epochs | 500 |
| Batch Size | 256 |
| Learning Rate | 0.1 |
| Training Samples | 56,000 |
| Test Samples | 14,000 |

---

## What's implemented from scratch

**Forward pass**
- Weight initialization with small random values (`* 0.01`)
- Matrix multiplication: `Z = W · X + b`
- ReLU activation for hidden layer
- Softmax activation for output layer (numerically stable)
- Cross-entropy loss with epsilon smoothing

**Backpropagation**
- Output layer gradient: `dZ² = ŷ - y` (softmax + cross-entropy combined derivative)
- Weight gradients: `dW = (1/m) · dZ · Aᵀ`
- Bias gradients: `db = (1/m) · Σ dZ`
- Hidden layer gradient through ReLU: `dZ¹ = dA¹ × (Z¹ > 0)`

**Training**
- Mini-batch gradient descent with data shuffling each epoch
- Gradient descent weight update: `W := W - α · dW`

---

## Visualizations

### Loss Curve
![Loss Curve](plots/loss_curve.png)

### Confusion Matrix
![Confusion Matrix](plots/confusion_matrix.png)

### Sample Predictions
![Sample Predictions](plots/sample_predictions.png)

---

## Project Structure

```
mnist-numpy-nn/
│
├── nn/
│   └── network.py          # NeuralNetwork class — forward, backward, update, train
├── notebooks/
│   └── mnist_nn.ipynb      # exploration, training, and visualizations
├── plots/
│   ├── loss_curve.png
│   ├── confusion_matrix.png
│   └── sample_predictions.png
├── train.py                # standalone training script
├── requirements.txt
└── README.md
```

---

## Run it yourself

```bash
git clone https://github.com/SUMEET1000/mnist-numpy-nn
cd mnist-numpy-nn
pip install -r requirements.txt
python train.py
```

Expected output:
```
Loading MNIST...
Training...
Epoch    0 | Loss: 1.1697 | Val Acc: 87.25%
Epoch   50 | Loss: 0.0468 | Val Acc: 97.16%
Epoch  100 | Loss: 0.0182 | Val Acc: 97.41%
...
Epoch  450 | Loss: 0.0014 | Val Acc: 97.66%

Final Test Accuracy: 97.66%
```

---

## Requirements

```
numpy
matplotlib
scikit-learn
```

---

## Key concepts demonstrated

- **Vectorized operations** — all computations run over entire batches using NumPy matrix ops, no Python loops over samples
- **Numerical stability** — softmax subtracts max before exponentiation; loss adds epsilon before log
- **Mini-batch gradient descent** — data shuffled and split into batches of 256 each epoch; far faster convergence than full-batch
- **Backprop through ReLU** — dead neuron masking via `(Z > 0)` boolean array
- **Cache pattern** — forward pass stores intermediate values (Z1, A1, Z2) for reuse in backward pass

---

## Related projects

- [Telco Customer Churn Prediction](https://github.com/SUMEET1000/telco-churn-prediction) — Full supervised ML pipeline: EDA, preprocessing, 4 models, class imbalance handling, threshold tuning (ROC-AUC: 0.84)
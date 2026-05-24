# 🧠 Neural Network From Scratch

A complete, production-grade neural network built with **pure NumPy** — no PyTorch, no TensorFlow. Trains on MNIST and achieves **>95% test accuracy**.

---

## Features

### Layers (Pure NumPy)
| Layer | Description |
|-------|-------------|
| `Linear` | Fully-connected with He/Xavier init |
| `ReLU` | Rectified Linear Unit |
| `LeakyReLU` | ReLU with configurable negative slope |
| `Sigmoid` | Logistic activation |
| `Softmax` | Probability output (fused with cross-entropy grad) |
| `BatchNorm` | Batch normalization with running stats |
| `Dropout` | Inverted dropout for regularization |

### Training
- ✅ **Forward pass** — full chain through all layers
- ✅ **Backward pass** — manual backpropagation
- ✅ **Adam optimizer** — with bias correction
- ✅ **SGD optimizer** — baseline
- ✅ **L2 Weight Decay** — regularization
- ✅ **Mini-batch training** — shuffled at each epoch

### Visualizations
- 📉 Loss curves (train + validation)
- 📈 Accuracy curves
- 🔢 Confusion matrix (10×10)
- 🎯 Per-class accuracy bar chart
- 🖼️ Sample predictions (correct + incorrect)
- 📋 Epoch-by-epoch training log table

---

## Quick Start

```bash
# 1. Install dependencies
pip install streamlit numpy matplotlib scikit-learn pandas

# 2. Run the app
streamlit run app.py
```

The app opens at **http://localhost:8502**

> MNIST downloads automatically via scikit-learn on first run (~12 MB).

---

## Project Structure

```
neural_network_scratch/
├── app.py          # Streamlit UI + training interface
├── neural_net.py   # Full neural net from scratch (NumPy only)
└── README.md
```

---

## Architecture

Default architecture achieving >95% accuracy:

```
Input [784]
  → Linear(784 → 256) + BatchNorm + ReLU + Dropout(0.2)
  → Linear(256 → 128) + BatchNorm + ReLU + Dropout(0.2)
  → Linear(128 → 10)  + Softmax
```

Configurable via the sidebar:
- 1–3 hidden layers (64 / 128 / 256 / 512 neurons each)
- Activation: ReLU, LeakyReLU, Sigmoid
- BatchNorm on/off
- Dropout rate 0–0.7

---

## How It Works

### Forward Pass
```python
for layer, activation, batchnorm, dropout in network:
    x = layer.forward(x)        # W·x + b
    x = batchnorm.forward(x)    # normalize
    x = activation.forward(x)   # non-linearity
    x = dropout.forward(x)      # regularize
```

### Backward Pass (Backpropagation)
```python
grad = (probs - y_onehot) / N   # softmax + cross-entropy combined
for layer, activation, batchnorm, dropout in reversed(network):
    grad = dropout.backward(grad)
    grad = activation.backward(grad)
    grad = batchnorm.backward(grad)
    grad = layer.backward(grad)   # stores dW, db
```

### Adam Update
```
m = β₁m + (1-β₁)∇        # 1st moment estimate
v = β₂v + (1-β₂)∇²       # 2nd moment estimate
m̂ = m / (1-β₁ᵗ)          # bias correction
v̂ = v / (1-β₂ᵗ)
θ ← θ - α · m̂ / (√v̂ + ε)
```

### Cross-Entropy Loss
```
L = -( 1/N ) Σᵢ Σₖ yᵢₖ · log(p̂ᵢₖ)
```

### Softmax + Cross-Entropy Gradient (fused for stability)
```
∂L/∂z = (p̂ - y) / N
```

---

## Achieving >95% Accuracy

Recommended config:

| Hyperparameter | Value |
|----------------|-------|
| Hidden layers  | 256 → 128 |
| Activation     | ReLU |
| BatchNorm      | ✅ On |
| Dropout        | 0.2 |
| Optimizer      | Adam |
| Learning rate  | 1e-3 |
| Epochs         | 20 |
| Batch size     | 128 |
| Weight decay   | 1e-4 |

---

## Dependencies

```
streamlit>=1.28
numpy>=1.24
matplotlib>=3.7
scikit-learn>=1.3    # MNIST loader + fetch_openml
pandas>=2.0          # Training log table
```


## 📸 Application Preview

<p align="center">
  <img src="Test.png" width="1000"/>
</p>
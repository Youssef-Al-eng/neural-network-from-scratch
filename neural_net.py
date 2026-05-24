"""
Pure NumPy Neural Network — Forward pass, Backprop, Weight updates.
Supports: Linear, ReLU, Sigmoid, Softmax, BatchNorm, Dropout.
"""
import numpy as np


# ── Activations ──────────────────────────────────────────────────────────────

class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class Sigmoid:
    def forward(self, x):
        self.out = 1 / (1 + np.exp(-np.clip(x, -500, 500)))
        return self.out

    def backward(self, dout):
        return dout * self.out * (1 - self.out)


class Softmax:
    def forward(self, x):
        shifted = x - x.max(axis=1, keepdims=True)
        exp_x   = np.exp(shifted)
        self.out = exp_x / exp_x.sum(axis=1, keepdims=True)
        return self.out

    def backward(self, dout):
        # Combined with cross-entropy: dout is already (ŷ - y)/n
        return dout


class LeakyReLU:
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def forward(self, x):
        self.x = x
        return np.where(x > 0, x, self.alpha * x)

    def backward(self, dout):
        return dout * np.where(self.x > 0, 1, self.alpha)


# ── Layers ────────────────────────────────────────────────────────────────────

class Linear:
    """Fully-connected layer with He/Xavier initialization."""
    def __init__(self, in_dim, out_dim, init="he"):
        if init == "he":
            scale = np.sqrt(2.0 / in_dim)
        else:
            scale = np.sqrt(1.0 / in_dim)
        self.W = np.random.randn(in_dim, out_dim) * scale
        self.b = np.zeros(out_dim)
        self.dW = None
        self.db = None
        # Adam state
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW = self.x.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T


class BatchNorm:
    def __init__(self, dim, eps=1e-5, momentum=0.9):
        self.gamma = np.ones(dim)
        self.beta  = np.zeros(dim)
        self.eps   = eps
        self.momentum = momentum
        self.running_mean = np.zeros(dim)
        self.running_var  = np.ones(dim)
        self.dgamma = None
        self.dbeta  = None
        # Adam state
        self.mg = np.zeros(dim); self.vg = np.zeros(dim)
        self.mb = np.zeros(dim); self.vb = np.zeros(dim)

    def forward(self, x, training=True):
        if training:
            mu  = x.mean(axis=0)
            var = x.var(axis=0)
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mu
            self.running_var  = self.momentum * self.running_var  + (1 - self.momentum) * var
        else:
            mu  = self.running_mean
            var = self.running_var
        self.x_norm = (x - mu) / np.sqrt(var + self.eps)
        self.var = var
        self.mu  = mu
        self.x   = x
        return self.gamma * self.x_norm + self.beta

    def backward(self, dout):
        n = dout.shape[0]
        self.dgamma = (dout * self.x_norm).sum(axis=0)
        self.dbeta  = dout.sum(axis=0)
        dx_norm = dout * self.gamma
        dvar = (-0.5 * dx_norm * (self.x - self.mu) * (self.var + self.eps) ** (-1.5)).sum(axis=0)
        dmu  = (-dx_norm / np.sqrt(self.var + self.eps)).sum(axis=0) + dvar * (-2 * (self.x - self.mu)).mean(axis=0)
        return dx_norm / np.sqrt(self.var + self.eps) + dvar * 2 * (self.x - self.mu) / n + dmu / n


class Dropout:
    def __init__(self, p=0.5):
        self.p    = p
        self.mask = None

    def forward(self, x, training=True):
        if training:
            self.mask = (np.random.rand(*x.shape) > self.p) / (1 - self.p)
            return x * self.mask
        return x

    def backward(self, dout):
        return dout * self.mask


# ── Losses ────────────────────────────────────────────────────────────────────

def cross_entropy_loss(probs, y_onehot):
    """probs: (N, C) softmax output, y_onehot: (N, C)"""
    eps = 1e-12
    return -np.mean(np.sum(y_onehot * np.log(probs + eps), axis=1))


def cross_entropy_grad(probs, y_onehot):
    """Combined softmax + cross-entropy gradient."""
    return (probs - y_onehot) / probs.shape[0]


# ── Network ───────────────────────────────────────────────────────────────────

class NeuralNetwork:
    """
    Flexible MLP supporting Linear, ReLU, Sigmoid, Softmax, BatchNorm, Dropout.
    Optimized with Adam by default.
    """
    def __init__(self, layer_dims, activations, use_batchnorm=True,
                 dropout_rate=0.0, optimizer="adam", lr=0.001,
                 weight_decay=1e-4):
        """
        layer_dims   : [input_dim, hidden1, ..., output_dim]
        activations  : list of 'relu'|'sigmoid'|'softmax'|'leaky_relu' per layer
        """
        assert len(activations) == len(layer_dims) - 1

        self.layers       = []
        self.act_fns      = []
        self.bn_layers    = []
        self.dropout_layers = []
        self.use_batchnorm  = use_batchnorm
        self.dropout_rate   = dropout_rate
        self.optimizer    = optimizer.lower()
        self.lr           = lr
        self.weight_decay = weight_decay
        self.t            = 0   # Adam timestep
        self.beta1, self.beta2, self.eps_adam = 0.9, 0.999, 1e-8

        act_map = {
            "relu":       ReLU,
            "sigmoid":    Sigmoid,
            "softmax":    Softmax,
            "leaky_relu": LeakyReLU,
        }

        for i in range(len(layer_dims) - 1):
            init = "he" if activations[i] in ("relu", "leaky_relu") else "xavier"
            self.layers.append(Linear(layer_dims[i], layer_dims[i + 1], init))
            self.act_fns.append(act_map[activations[i]]())

            # BatchNorm before final softmax layer not recommended
            if use_batchnorm and activations[i] != "softmax":
                self.bn_layers.append(BatchNorm(layer_dims[i + 1]))
            else:
                self.bn_layers.append(None)

            if dropout_rate > 0 and activations[i] not in ("softmax",):
                self.dropout_layers.append(Dropout(dropout_rate))
            else:
                self.dropout_layers.append(None)

    def forward(self, x, training=True):
        out = x
        for layer, act, bn, drop in zip(self.layers, self.act_fns, self.bn_layers, self.dropout_layers):
            out = layer.forward(out)
            if bn is not None:
                out = bn.forward(out, training)
            out = act.forward(out)
            if drop is not None:
                out = drop.forward(out, training)
        return out

    def backward(self, probs, y_onehot):
        grad = cross_entropy_grad(probs, y_onehot)
        for layer, act, bn, drop in zip(
            reversed(self.layers), reversed(self.act_fns),
            reversed(self.bn_layers), reversed(self.dropout_layers)
        ):
            if drop is not None:
                grad = drop.backward(grad)
            grad = act.backward(grad)
            if bn is not None:
                grad = bn.backward(grad)
            grad = layer.backward(grad)

    def _adam_update(self, param, grad, m, v):
        self.t += 1
        m[:] = self.beta1 * m + (1 - self.beta1) * grad
        v[:] = self.beta2 * v + (1 - self.beta2) * grad ** 2
        m_hat = m / (1 - self.beta1 ** self.t)
        v_hat = v / (1 - self.beta2 ** self.t)
        return param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps_adam)

    def update_weights(self):
        for layer, bn in zip(self.layers, self.bn_layers):
            # L2 regularization
            dW = layer.dW + self.weight_decay * layer.W

            if self.optimizer == "adam":
                layer.W = self._adam_update(layer.W, dW, layer.mW, layer.vW)
                layer.b = self._adam_update(layer.b, layer.db, layer.mb, layer.vb)
                if bn is not None:
                    bn.gamma = self._adam_update(bn.gamma, bn.dgamma, bn.mg, bn.vg)
                    bn.beta  = self._adam_update(bn.beta,  bn.dbeta,  bn.mb, bn.vb)
            else:  # SGD
                layer.W -= self.lr * dW
                layer.b -= self.lr * layer.db
                if bn is not None:
                    bn.gamma -= self.lr * bn.dgamma
                    bn.beta  -= self.lr * bn.dbeta

    def predict(self, x):
        probs = self.forward(x, training=False)
        return np.argmax(probs, axis=1)

    def evaluate(self, x, y):
        preds  = self.predict(x)
        labels = np.argmax(y, axis=1)
        return np.mean(preds == labels)


# ── Training loop ─────────────────────────────────────────────────────────────

def train(model, X_train, y_train, X_val, y_val,
          epochs=20, batch_size=128, callback=None):
    n = X_train.shape[0]
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        # Shuffle
        idx = np.random.permutation(n)
        X_s, y_s = X_train[idx], y_train[idx]

        epoch_loss = 0.0
        n_batches  = 0

        for start in range(0, n, batch_size):
            xb = X_s[start:start + batch_size]
            yb = y_s[start:start + batch_size]

            probs = model.forward(xb, training=True)
            loss  = cross_entropy_loss(probs, yb)
            model.backward(probs, yb)
            model.update_weights()
            epoch_loss += loss
            n_batches  += 1

        # Eval
        train_acc = model.evaluate(X_train, y_train)
        val_acc   = model.evaluate(X_val,   y_val)

        val_probs = model.forward(X_val, training=False)
        val_loss  = cross_entropy_loss(val_probs, y_val)

        history["train_loss"].append(epoch_loss / n_batches)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if callback:
            callback(epoch, epochs, history)

    return history


# ── MNIST loader ──────────────────────────────────────────────────────────────

def load_mnist():
    """Downloads MNIST via sklearn if available, else generates synthetic data."""
    try:
        from sklearn.datasets import fetch_openml
        mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        X = mnist.data.astype(np.float32) / 255.0
        y = mnist.target.astype(int)
        X_train, X_test = X[:60000], X[60000:]
        y_train, y_test = y[:60000], y[60000:]
    except Exception:
        # Synthetic fallback
        rng = np.random.default_rng(0)
        X_train = rng.random((5000, 784)).astype(np.float32)
        y_train = rng.integers(0, 10, 5000)
        X_test  = rng.random((1000, 784)).astype(np.float32)
        y_test  = rng.integers(0, 10, 1000)

    return X_train, y_train, X_test, y_test


def to_onehot(y, n_classes=10):
    oh = np.zeros((len(y), n_classes))
    oh[np.arange(len(y)), y] = 1
    return oh

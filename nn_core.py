"""
nn_core.py  --  shared neural-network code for Phase 4 (Math 405 EPL project).

Everything the optimizer comparison needs lives here, so Joud's batch GD and
Alanoud's SGD / Adam all use the SAME data, network, initial weights and loss.

Network:  9 inputs -> 16 hidden (ReLU) -> 3 outputs (softmax)   [home / draw / away = 0 / 1 / 2]
Data:     epl_nn_data.npz  (train <= 2021/22, validation 2022/23, test 2023/24-2024/25,
          features standardized with TRAIN statistics only)

The only thing an optimizer has to do is use  loss_and_grads(params, X, y)  to update params.
"""
import numpy as np

SEEDS = [0, 1, 2, 3, 4]      # agreed random seeds for the initial weights
N_IN, N_HIDDEN, N_OUT = 9, 16, 3


# data
def load_data(path="epl_nn_data.npz"):
    D = np.load(path)
    return (D["X_train"], D["y_train"], D["X_val"], D["y_val"], D["X_test"], D["y_test"])


# network
def init_params(seed=0, n_in=N_IN, n_hidden=N_HIDDEN, n_out=N_OUT):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": 0.1 * rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)),
        "b2": np.zeros(n_out),
    }


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)          # subtract row max: stops overflow, same answer
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def forward(params, X):
    Z1 = X @ params["W1"] + params["b1"]
    H = np.maximum(0, Z1)                          # ReLU
    P = softmax(H @ params["W2"] + params["b2"])
    return Z1, H, P


def cross_entropy(P, y):
    return -np.mean(np.log(P[np.arange(len(y)), y] + 1e-12))


def accuracy(P, y):
    return np.mean(P.argmax(axis=1) == y)


def backward(params, X, y, Z1, H, P):
    n = len(y)
    Y = np.zeros_like(P)
    Y[np.arange(n), y] = 1
    dZ2 = (P - Y) / n                              # softmax + cross-entropy gradient
    grads = {"W2": H.T @ dZ2, "b2": dZ2.sum(axis=0)}
    dZ1 = (dZ2 @ params["W2"].T) * (Z1 > 0)       # back through W2, then through ReLU
    grads["W1"], grads["b1"] = X.T @ dZ1, dZ1.sum(axis=0)
    return grads


def loss_and_grads(params, X, y):
    """Loss and gradients on whatever rows (X, y) you pass in: all of them for batch GD,
    a mini-batch for SGD / Adam."""
    Z1, H, P = forward(params, X)
    return cross_entropy(P, y), backward(params, X, y, Z1, H, P)


def evaluate(params, X, y):
    P = forward(params, X)[2]
    return cross_entropy(P, y), accuracy(P, y)


# batch gradient descent (Joud's baseline)
def train_gd(params, X, y, X_val, y_val, lr=0.1, epochs=500, print_every=0):
    """Full-batch GD.  Returns (params at the best validation epoch, history).
    history has per-epoch train/val loss and accuracy, plus 'best_epoch'."""
    params = {k: v.copy() for k, v in params.items()}
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val, best_params, best_epoch = np.inf, None, 0
    for epoch in range(epochs):
        loss, grads = loss_and_grads(params, X, y)
        for k in params:
            params[k] -= lr * grads[k]
        tl, ta = evaluate(params, X, y)
        vl, va = evaluate(params, X_val, y_val)
        hist["train_loss"].append(tl); hist["train_acc"].append(ta)
        hist["val_loss"].append(vl);   hist["val_acc"].append(va)
        if vl < best_val:
            best_val, best_epoch = vl, epoch
            best_params = {k: v.copy() for k, v in params.items()}
        if print_every and epoch % print_every == 0:
            print(f"epoch {epoch:4d}  train loss {tl:.4f}  val loss {vl:.4f}  val acc {va:.3f}")
    hist["best_epoch"] = best_epoch
    return best_params, hist


def epochs_to_reach(hist, target):
    """First epoch at which validation loss is <= target (None if never): a speed measure."""
    for e, v in enumerate(hist["val_loss"]):
        if v <= target:
            return e
    return None

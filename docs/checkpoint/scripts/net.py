"""A small network trainer with dropout in NumPy; the result is an ordinary scikit-learn MLPClassifier."""
import copy, time
import numpy as np
from sklearn.neural_network import MLPClassifier
def as_classifier(weights, biases):
    """An MLPClassifier with these weights (ReLU layers, one logistic output)."""
    sizes = [w.shape[1] for w in weights[:-1]]; net = MLPClassifier(tuple(sizes), max_iter=1, batch_size=2)
    net.partial_fit(np.zeros((2, weights[0].shape[0]), np.float32), [0, 1], classes=[0, 1]); net.coefs_ = [w.astype(np.float32) for w in weights]; net.intercepts_ = [b.astype(np.float32) for b in biases]; net._optimizer = None
    return net
def together(networks):
    """One network whose log odds are the mean of the log odds of several networks (blocks on the diagonal)."""
    from scipy.linalg import block_diag
    n = len(networks); first = np.concatenate([w.coefs_[0] for w in networks], 1); middle = [block_diag(*[w.coefs_[k] for w in networks]) for k in range(1, len(networks[0].coefs_) - 1)]; last = np.concatenate([w.coefs_[-1] for w in networks]) / n
    return as_classifier([first, *middle, last], [*[np.concatenate([w.intercepts_[k] for w in networks]) for k in range(len(networks[0].intercepts_) - 1)], np.mean([w.intercepts_[-1] for w in networks], 0)])
def fit(rows, labels, share, layers, epochs, seed, drop=0.0, hide=0.0, decay=0.0, rate=1e-3, batch=512, mix=0.0, at_once=50_000, end=1.0, log=None):
    """Adam on the log loss. drop: share of the inputs hidden, hide: share of the units hidden, decay: weight decay (as sklearn's alpha / batch)."""
    rng = np.random.default_rng(seed); size = [rows.shape[1], *layers, 1]; f = np.float32
    W = [rng.uniform(-1, 1, (a, b)).astype(f) * f((6 / (a + b)) ** .5 if b > 1 else (2 / (a + b)) ** .5) for a, b in zip(size, size[1:])]; B = [np.zeros(b, f) for b in size[1:]]
    P = [*W, *B]; M = [np.zeros_like(p) for p in P]; V = [np.zeros_like(p) for p in P]; mean, step, L = None, 0, len(W); n = len(rows); t0 = time.time(); total = epochs * (n // batch)
    for epoch in range(epochs):
        order = rng.choice(n, n, p=share); lost = 0.0
        for s in range(0, n - batch + 1, at_once):
            some = order[s : s + at_once]; block = rows[np.sort(some)].astype(f) if False else rows[some].astype(f); target = labels[some].astype(f)
            for i in range(0, len(some) - batch + 1, batch):
                x, y = block[i : i + batch], target[i : i + batch, None]
                if mix: l = rng.beta(mix, mix, (batch, 1)).astype(f); x = l * x + (1 - l) * x[::-1]; y = l * y + (1 - l) * y[::-1]
                if drop: x = x * (rng.random(x.shape, f) >= drop) * f(1 / (1 - drop))
                A = [x]; K = []
                for k in range(L):
                    z = A[-1] @ W[k] + B[k]
                    if k < L - 1:
                        on = z > 0
                        if hide: on &= rng.random(z.shape, f) >= hide
                        K.append(on); z = z * on * f(1 / (1 - hide))
                    A.append(z)
                p = 1 / (1 + np.exp(-A[-1])); d = (p - y) / f(batch); G = [None] * (2 * L); lost += float(np.abs(p - y).mean())
                for k in range(L - 1, -1, -1):
                    G[k] = A[k].T @ d + f(decay) * W[k]; G[L + k] = d.sum(0)
                    if k: d = (d @ W[k].T) * K[k - 1] * f(1 / (1 - hide))
                step += 1; lr = rate * (end + (1 - end) * (1 - step / total)) * (1 - .999**step) ** .5 / (1 - .9**step)
                for q, g, m, v in zip(P, G, M, V): m *= f(.9); m += f(.1) * g; v *= f(.999); v += f(.001) * g * g; q -= f(lr) * m / (np.sqrt(v) + f(1e-8))
        count = epoch + 1 - epochs // 2
        if count >= 1: mean = copy.deepcopy(P) if count == 1 else [a + (b - a) / count for a, b in zip(mean, P)]
        if log: log(epoch + 1, lost / max(1, n // batch), time.time() - t0)
    return as_classifier(mean[:L], mean[L:])

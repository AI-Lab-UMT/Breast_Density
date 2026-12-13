"""Batched NumPy re-implementation of the paper's shallow network (Keras recipe):
4 inputs -> Dense(16, ReLU) -> Dense(K, softmax); Glorot-uniform kernels, zero biases;
Adam (lr 1e-3, b1 .9, b2 .999, eps 1e-7); focal loss (alpha .46, gamma 2, mean over batch);
20 epochs, batch 8, reshuffled every epoch, last partial batch kept.
Many independent models (different data splits / seeds) are trained simultaneously."""
import numpy as np


def train_many(X, y, train_sets, K, seeds, epochs=20, batch=8, lr=1e-3, hidden=16,
               loss='focal', alpha=0.46, gamma=2.0, class_weight=None, oversample=False):
    """X: (n,f) float array (already scaled per model if needed -> pass list via Xs);
    train_sets: list of index arrays (one per model); seeds: list of ints.
    X may also be a list of per-model scaled matrices (same row order)."""
    M = len(train_sets)
    per_model_X = isinstance(X, list)
    f = (X[0] if per_model_X else X).shape[1]
    rngs = [np.random.default_rng(s) for s in seeds]
    W1 = np.empty((M, f, hidden)); W2 = np.empty((M, hidden, K))
    l1 = np.sqrt(6.0 / (f + hidden)); l2 = np.sqrt(6.0 / (hidden + K))
    for m, r in enumerate(rngs):
        W1[m] = r.uniform(-l1, l1, (f, hidden)); W2[m] = r.uniform(-l2, l2, (hidden, K))
    b1 = np.zeros((M, 1, hidden)); b2 = np.zeros((M, 1, K))
    params = [W1, b1, W2, b2]
    mom = [np.zeros_like(p) for p in params]; vel = [np.zeros_like(p) for p in params]
    t = np.zeros(M)
    b1m, b2m, eps = 0.9, 0.999, 1e-7
    if per_model_X:
        Xstack = np.stack(X)  # (M,n,f)
    # per-sample weights
    cw = None
    if class_weight is not None:
        cw = np.asarray(class_weight, float)
    eye = np.eye(K)
    for ep in range(epochs):
        orders = []
        for m in range(M):
            tr = train_sets[m]
            if oversample:
                yt = y[tr]; cnt = np.bincount(yt, minlength=K); top = cnt.max()
                parts = [tr[yt == c] for c in range(K) if cnt[c] > 0]
                tr = np.concatenate([np.concatenate([p, rngs[m].choice(p, top - len(p), replace=True)]) for p in parts])
            orders.append(rngs[m].permutation(tr))
        L = max(len(o) for o in orders); S = int(np.ceil(L / batch))
        idx = np.full((M, S * batch), -1, dtype=np.int64)
        for m, o in enumerate(orders):
            idx[m, :len(o)] = o
        for s in range(S):
            bi = idx[:, s * batch:(s + 1) * batch]  # (M,B)
            valid = bi >= 0
            nval = valid.sum(1)
            active = nval > 0
            if not active.any():
                continue
            safe = np.where(valid, bi, 0)
            if per_model_X:
                xb = np.take_along_axis(Xstack, safe[:, :, None].repeat(f, 2), axis=1)
            else:
                xb = X[safe]  # (M,B,f)
            yb = y[safe]
            pre = xb @ W1 + b1
            h = np.maximum(pre, 0.0)
            z = h @ W2 + b2
            z = z - z.max(-1, keepdims=True)
            ez = np.exp(z); p = ez / ez.sum(-1, keepdims=True)
            oh = eye[yb]
            pt = np.clip((p * oh).sum(-1), 1e-7, 1 - 1e-7)
            if loss == 'focal':
                g = gamma * (1 - pt) ** (gamma - 1) * pt * np.log(pt) - (1 - pt) ** gamma
                coef = alpha * g
            else:  # cross-entropy
                coef = -np.ones_like(pt)
            w = valid.astype(float)
            if cw is not None:
                w = w * cw[yb]
            dz = (coef * w)[..., None] * (oh - p) / np.maximum(nval, 1)[:, None, None]
            gW2 = np.transpose(h, (0, 2, 1)) @ dz
            gb2 = dz.sum(1, keepdims=True)
            dh = (dz @ np.transpose(W2, (0, 2, 1))) * (pre > 0)
            gW1 = np.transpose(xb, (0, 2, 1)) @ dh
            gb1 = dh.sum(1, keepdims=True)
            grads = [gW1, gb1, gW2, gb2]
            t = t + active
            a = (lr * np.sqrt(1 - b2m ** np.maximum(t, 1)) / (1 - b1m ** np.maximum(t, 1)))
            am = active.astype(float)
            for k, (P, G) in enumerate(zip(params, grads)):
                shp = (M,) + (1,) * (P.ndim - 1)
                A = am.reshape(shp)
                mom[k] = mom[k] * (1 - A) + A * (b1m * mom[k] + (1 - b1m) * G)
                vel[k] = vel[k] * (1 - A) + A * (b2m * vel[k] + (1 - b2m) * G * G)
                P -= A * a.reshape(shp) * mom[k] / (np.sqrt(vel[k]) + eps)
    return params


def predict(params, X, m=None):
    W1, b1, W2, b2 = params
    sl = slice(None) if m is None else slice(m, m + 1)
    h = np.maximum(X @ W1[sl] + b1[sl], 0)
    z = h @ W2[sl] + b2[sl]
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(-1, keepdims=True)
    return p if m is None else p[0]

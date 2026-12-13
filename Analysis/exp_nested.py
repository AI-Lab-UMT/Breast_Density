import os
"""Nested cross-validation of the network's hyperparameters (hidden units x epochs) on the first 20 partitions:
inner patient-grouped 5-fold CV on each outer training set selects the configuration with the best inner AUC,
which is refitted on the outer training set and evaluated once on the outer test fold."""
import sys, time, pickle, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from mlp import train_many, predict

D, _ = dataset()
X = D[MARK].values; y4 = D.cls.values; g = D.gid.values
GRID = list(itertools.product([4, 8, 16, 32], [10, 20, 40]))
OUTER = [(r, fi, tr, te) for r in range(20) for fi, (tr, te) in enumerate(folds(y4, g, r))]
RES = {}
t0 = time.time()
for task in ['AB_CD', 'ABCD']:
    K = 4 if task == 'ABCD' else 2
    y = y4 if K == 4 else (y4 >= 2).astype(int)
    # inner splits
    inner = []
    for (r, fi, tr, te) in OUTER:
        sp = StratifiedGroupKFold(5, shuffle=True, random_state=1000 + r).split(np.zeros(len(tr)), y4[tr], g[tr])
        for ii, (itr, ite) in enumerate(sp):
            inner.append((r, fi, tr[itr], tr[ite]))
    Xs_in = [scale(X[a], X) for (_, _, a, _) in inner]
    score = {}
    for (h, ep) in GRID:
        P = train_many(Xs_in, y, [a for (_, _, a, _) in inner], K, [7 * i + h + ep for i in range(len(inner))], hidden=h, epochs=ep)
        s = np.zeros(len(OUTER))
        for m, (r, fi, a, b) in enumerate(inner):
            p = predict(P, Xs_in[m][b], m)
            s[m // 5] += (roc_auc_score(y[b], p[:, 1]) if K == 2 else ovr_auc(y[b], p, K)) / 5
        score[(h, ep)] = s
        print(task, h, ep, 'mean inner AUC %.4f' % s.mean(), '%.0fs' % (time.time() - t0), flush=True)
    best = [max(GRID, key=lambda c: score[c][o]) for o in range(len(OUTER))]
    # refit selected configs on outer training sets (grouped by config)
    out = [None] * len(OUTER)
    for c in set(best):
        ids = [o for o in range(len(OUTER)) if best[o] == c]
        Xs = [scale(X[OUTER[o][2]], X) for o in ids]
        P = train_many(Xs, y, [OUTER[o][2] for o in ids], K, [99 + o for o in ids], hidden=c[0], epochs=c[1])
        for m, o in enumerate(ids):
            te = OUTER[o][3]; p = predict(P, Xs[m][te], m)
            rec = dict(cfg=c); rec.update(metrics(y[te], p, K)); out[o] = rec
    RES[task] = dict(best=best, outer=out, inner_scores={str(k): v.tolist() for k, v in score.items()})
    pickle.dump(RES, open('results/res_nested.pkl', 'wb'))
    from collections import Counter
    print(task, 'selected:', Counter(best).most_common(), {k: '%.2f±%.2f' % (100 * np.mean([o[k] for o in out]), 100 * np.std([o[k] for o in out])) for k in ['acc', 'bacc', 'auc', 'mcc']}, flush=True)

import os
"""Primary protocol: 100 runs x patient-grouped stratified 5-fold CV (folds re-drawn every run,
scaler fitted on training folds) = 500 models per task. Also: initialization-only analysis,
threshold tuning on training folds, permutation importance."""
import sys, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from mlp import train_many, predict

D, _ = dataset()
X = D[MARK].values; y4 = D.cls.values; g = D.gid.values
n = len(D)
RUNS = 100
OUT = {}


def run_block(task, runs, seeds_fn, fold_fn):
    K = 4 if task == 'ABCD' else 2
    y = y4 if K == 4 else (y4 >= 2).astype(int)
    trs, tes, Xs, meta = [], [], [], []
    for r in runs:
        for fi, (tr, te) in enumerate(fold_fn(r)):
            trs.append(tr); tes.append(te); Xs.append(scale(X[tr], X)); meta.append((r, fi))
    P = train_many(Xs, y, trs, K, [seeds_fn(r, fi) for (r, fi) in meta])
    res = []
    rng = np.random.default_rng(7)
    for m, (r, fi) in enumerate(meta):
        pte = predict(P, Xs[m][tes[m]], m)
        rec = dict(run=r, fold=fi, te=tes[m], p=pte)
        rec.update(metrics(y[tes[m]], pte, K))
        if K == 2:
            ptr = predict(P, Xs[m][trs[m]], m)[:, 1]; ytr = y[trs[m]]
            # Youden threshold on training predictions
            ths = np.unique(np.quantile(ptr, np.linspace(0, 1, 401)))
            sens = np.array([(ptr[ytr == 1] >= t).mean() for t in ths])
            spec = np.array([(ptr[ytr == 0] < t).mean() for t in ths])
            tY = ths[np.argmax(sens + spec - 1)]
            t80 = np.quantile(ptr[ytr == 0], 0.80)
            for name, t in [('youden', tY), ('spec80', t80)]:
                yp = (pte[:, 1] >= t).astype(int)
                mm = metrics(y[tes[m]], pte, 2, yp)
                for k in ['acc', 'bacc', 'sens', 'spec', 'ppv', 'npv', 'mcc', 'f1m']:
                    rec[f'{name}_{k}'] = mm[k]
                rec[f'{name}_t'] = t
        # permutation importance (test fold)
        Xte = Xs[m][tes[m]]
        base_auc = rec['auc']; base_bacc = rec['bacc']
        for j in range(4):
            Xp = Xte.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            pp = predict(P, Xp, m)
            mm = metrics(y[tes[m]], pp, K)
            rec[f'pi_auc_{j}'] = base_auc - mm['auc']; rec[f'pi_bacc_{j}'] = base_bacc - mm['bacc']
        res.append(rec)
    return res


if __name__ == '__main__':
    fold_cache = {r: folds(y4, g, r) for r in range(RUNS)}
    for task in ['AB_CD', 'ABCD']:
        allres = []
        t0 = time.time()
        for b in range(0, RUNS, 20):
            allres += run_block(task, range(b, b + 20), lambda r, fi: 10_000 + 10 * r + fi, lambda r: fold_cache[r])
            print(task, 'runs', b + 20, '%.0fs' % (time.time() - t0), flush=True)
        OUT[task] = allres
        # initialization-only: partition of run 0, 100 seeds
        initres = []
        for b in range(0, 100, 20):
            initres += run_block(task, range(b, b + 20), lambda r, fi: 50_000 + 10 * r + fi, lambda r: fold_cache[0])
        OUT[task + '_init'] = initres
        print(task, 'init-only done', flush=True)
    pickle.dump(dict(OUT=OUT, n=n, y4=y4, gid=g), open('results/res_main.pkl', 'wb'))
    print('saved')

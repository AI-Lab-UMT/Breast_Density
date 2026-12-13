import os
"""Comparators, marker subsets, imbalance strategies and alternative bimodality metrics,
all on the first 20 of the 100 patient-grouped partitions (100 test folds per configuration)."""
import sys, time, pickle, itertools, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')
from common import *
from mlp import train_many, predict
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from statsmodels.miscmodels.ordinal_model import OrderedModel

D, _ = dataset()
y4 = D.cls.values; g = D.gid.values
RUNS = range(20)
FOLDS = {r: folds(y4, g, r) for r in RUNS}
OUT = {}


def lab(task):
    return (y4 if task == 'ABCD' else (y4 >= 2).astype(int)), (4 if task == 'ABCD' else 2)


def run_mlp(task, cols, **kw):
    y, K = lab(task)
    X = D[cols].values
    trs, tes, Xs, meta = [], [], [], []
    for r in RUNS:
        for fi, (tr, te) in enumerate(FOLDS[r]):
            trs.append(tr); tes.append(te); Xs.append(scale(X[tr], X)); meta.append((r, fi))
    P = train_many(Xs, y, trs, K, [10_000 + 10 * r + fi for (r, fi) in meta], **kw)
    res = []
    for m, (r, fi) in enumerate(meta):
        p = predict(P, Xs[m][tes[m]], m)
        rec = dict(run=r, fold=fi, te=tes[m], p=p, ntr=len(trs[m]))
        rec.update(metrics(y[tes[m]], p, K)); res.append(rec)
    return res


def run_sk(task, cols, make, kind='proba'):
    y, K = lab(task)
    X = D[cols].values
    res = []
    for r in RUNS:
        for fi, (tr, te) in enumerate(FOLDS[r]):
            Xs = scale(X[tr], X)
            if kind == 'ordinal':
                mod = OrderedModel(y[tr], Xs[tr], distr='logit').fit(method='bfgs', disp=False, maxiter=500)
                p = np.asarray(mod.predict(Xs[te]))
            else:
                clf = make().fit(Xs[tr], y[tr])
                if kind == 'proba':
                    p = clf.predict_proba(Xs[te])
                else:  # decision scores (SVM): softmax over OvR scores only for ranking
                    s = clf.decision_function(Xs[te])
                    if K == 2:
                        s = np.c_[-s, s]
                    e = np.exp(s - s.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
                    yp = clf.predict(Xs[te])
                    rec = dict(run=r, fold=fi, te=te, p=p, ntr=len(tr)); rec.update(metrics(y[te], p, K, yp)); res.append(rec)
                    continue
            rec = dict(run=r, fold=fi, te=te, p=p, ntr=len(tr)); rec.update(metrics(y[te], p, K)); res.append(rec)
    return res


def save():
    pickle.dump(OUT, open('results/res_compare.pkl', 'wb'))


if __name__ == '__main__':
    t0 = time.time()
    for task in ['AB_CD', 'ABCD']:
        y, K = lab(task)
        cw = len(y) / (K * np.bincount(y))
        OUT[(task, 'MLP (focal, ref)')] = run_mlp(task, MARK)
        OUT[(task, 'MLP, cross-entropy')] = run_mlp(task, MARK, loss='ce')
        OUT[(task, 'MLP, weighted CE')] = run_mlp(task, MARK, loss='ce', class_weight=cw)
        OUT[(task, 'MLP, focal + oversampling')] = run_mlp(task, MARK, oversample=True)
        print(task, 'mlp variants %.0fs' % (time.time() - t0), flush=True); save()
        OUT[(task, 'Logistic regression')] = run_sk(task, MARK, lambda: LogisticRegression(max_iter=2000))
        OUT[(task, 'Logistic regression, balanced')] = run_sk(task, MARK, lambda: LogisticRegression(max_iter=2000, class_weight='balanced'))
        OUT[(task, 'SVM (RBF)')] = run_sk(task, MARK, lambda: SVC(C=1.0, gamma='scale'), kind='score')
        OUT[(task, 'Random forest')] = run_sk(task, MARK, lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=2, random_state=0))
        OUT[(task, 'Gradient boosting')] = run_sk(task, MARK, lambda: HistGradientBoostingClassifier(random_state=0))
        if task == 'ABCD':
            OUT[(task, 'Ordinal logistic')] = run_sk(task, MARK, None, kind='ordinal')
        print(task, 'sklearn %.0fs' % (time.time() - t0), flush=True); save()
        # marker subsets (MLP)
        for k in range(1, 5):
            for sub in itertools.combinations(MARK, k):
                if k == 4:
                    continue
                OUT[(task, 'subset ' + '+'.join(sub))] = run_mlp(task, list(sub))
        print(task, 'subsets %.0fs' % (time.time() - t0), flush=True); save()
        # alternative bimodality metrics in place of M1
        for alt in ['BI_poly', 'SBC_poly', 'HDT_poly']:
            OUT[(task, f'MLP, M1 replaced by {alt[:-5]}')] = run_mlp(task, [alt, 'M2', 'M3', 'M4'])
        # ROI size as an extra input (confounding check)
        D['logroi'] = np.log(D['size_polygon_roi2_poly'].values)
        OUT[(task, 'MLP + ROI size')] = run_mlp(task, MARK + ['logroi'])
        OUT[(task, 'LR, ROI size only')] = run_sk(task, ['logroi'], lambda: LogisticRegression(max_iter=2000))
        print(task, 'alternatives %.0fs' % (time.time() - t0), flush=True); save()
    print('done')

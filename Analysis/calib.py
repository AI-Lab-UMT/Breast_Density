import os
"""Calibration of the primary AB/CD and A/B/C/D networks: reliability, ECE, Brier,
and cross-fitted recalibration (Platt / temperature fitted on the out-of-fold predictions of the other four folds)."""
import sys, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

R = pickle.load(open('results/res_main.pkl', 'rb'))
OUT = R['OUT']; y4 = R['y4']; n = len(y4)
res_out = {}
for task in ['AB_CD', 'ABCD']:
    K = 2 if task == 'AB_CD' else 4
    y = (y4 >= 2).astype(int) if K == 2 else y4
    recs = OUT[task]
    runs = sorted(set(r['run'] for r in recs))
    raw_e, cal_e, raw_b, cal_b, rel_raw, rel_cal = [], [], [], [], [], []
    cal_metrics = []
    for run in runs[:100]:
        rr = [r for r in recs if r['run'] == run]
        oof = np.zeros((n, K)); fold_of = np.zeros(n, int)
        for r in rr:
            oof[r['te']] = r['p']; fold_of[r['te']] = r['fold']
        cal = np.zeros_like(oof)
        for f in range(5):
            tr = fold_of != f; te = fold_of == f
            if K == 2:
                z = np.log(np.clip(oof[:, 1], 1e-7, 1 - 1e-7) / np.clip(oof[:, 0], 1e-7, 1))
                lr = LogisticRegression(C=1e6).fit(z[tr, None], y[tr])
                pc = lr.predict_proba(z[te, None]); cal[te] = pc
            else:
                logp = np.log(np.clip(oof, 1e-7, 1))
                def nll(T):
                    s = logp[tr] / T[0]; s = s - s.max(1, keepdims=True)
                    return -(s[np.arange(tr.sum()), y[tr]] - np.log(np.exp(s).sum(1))).mean()
                T = minimize(nll, [1.0], bounds=[(0.05, 20)]).x[0]
                s = logp[te] / T; s = s - s.max(1, keepdims=True); e = np.exp(s); cal[te] = e / e.sum(1, keepdims=True)
        oh = np.eye(K)[y]
        raw_e.append(ece(y, oof)); cal_e.append(ece(y, cal))
        raw_b.append(np.mean(((oof - oh) ** 2).sum(1))); cal_b.append(np.mean(((cal - oh) ** 2).sum(1)))
        cal_metrics.append(metrics(y, cal, K))
        if run == 0:
            # reliability curve for P(dense) (binary) or top-label confidence (4-class)
            for P_, store in [(oof, rel_raw), (cal, rel_cal)]:
                conf = P_[:, 1] if K == 2 else P_.max(1)
                hit = (y == 1) if K == 2 else (P_.argmax(1) == y)
                edges = np.linspace(0, 1, 11)
                for a, b in zip(edges[:-1], edges[1:]):
                    m = (conf > a) & (conf <= b)
                    if m.sum() >= 10:
                        store.append((float(conf[m].mean()), float(hit[m].mean()), int(m.sum())))
    res_out[task] = dict(ece_raw=[float(np.mean(raw_e) * 100), float(np.std(raw_e) * 100)], ece_cal=[float(np.mean(cal_e) * 100), float(np.std(cal_e) * 100)],
                         brier_raw=[float(np.mean(raw_b)), float(np.std(raw_b))], brier_cal=[float(np.mean(cal_b)), float(np.std(cal_b))],
                         rel_raw=rel_raw, rel_cal=rel_cal,
                         cal_metrics={k: float(100 * np.nanmean([c[k] for c in cal_metrics])) for k in cal_metrics[0]})
    print(task, {k: v for k, v in res_out[task].items() if not k.startswith('rel')})
json.dump(res_out, open('results/res_calib.json', 'w'), indent=1)

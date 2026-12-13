import os
import sys, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy import stats
from statsmodels.stats.multitest import multipletests
O = pickle.load(open('results/res_compare.pkl', 'rb'))
S = {}
def nb_test(a, b, ntr, nte):
    d = np.asarray(a) - np.asarray(b); k = len(d)
    var = np.var(d, ddof=1) * (1 / k + nte / ntr)
    t = d.mean() / np.sqrt(var) if var > 0 else 0.0
    return d.mean(), 2 * stats.t.sf(abs(t), k - 1)
for task in ['AB_CD', 'ABCD']:
    ref = O[(task, 'MLP (focal, ref)')]
    names = [k[1] for k in O if k[0] == task]
    rows = {}
    for nm in names:
        res = O[(task, nm)]
        keys = ['acc', 'bacc', 'auc', 'f1m', 'mcc'] + (['qwk', 'rec0', 'rec3'] if task == 'ABCD' else ['sens', 'spec', 'ap_ab'])
        r = {k: [100 * np.nanmean([x[k] for x in res]), 100 * np.nanstd([x[k] for x in res])] for k in keys}
        ntr = np.mean([x['ntr'] for x in res]); nte = np.mean([len(x['te']) for x in res])
        for k in ['bacc', 'auc', 'mcc']:
            dm, p = nb_test([x[k] for x in res], [x[k] for x in ref], ntr, nte)
            r[f'd_{k}'] = 100 * dm; r[f'p_{k}'] = p
        rows[nm] = r
    # Holm within comparators (excluding ref) for bacc and auc
    for k in ['bacc', 'auc', 'mcc']:
        nm2 = [n for n in names if n != 'MLP (focal, ref)']
        adj = multipletests([rows[n][f'p_{k}'] for n in nm2], method='holm')[1]
        for n, a in zip(nm2, adj): rows[n][f'ph_{k}'] = a
    S[task] = rows
    print('=====', task)
    for nm, r in rows.items():
        print('%-38s' % nm, ' '.join('%s=%.2f±%.2f' % (k, v[0], v[1]) for k, v in r.items() if isinstance(v, list)),
              '| dBAcc=%.2f p=%.3g  dAUC=%.2f p=%.3g' % (r['d_bacc'], r.get('ph_bacc', np.nan), r['d_auc'], r.get('ph_auc', np.nan)))
json.dump(S, open('results/summary_compare.json', 'w'), indent=1)

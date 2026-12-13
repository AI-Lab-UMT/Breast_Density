import os
import sys, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

R = pickle.load(open('results/res_main.pkl', 'rb'))
OUT = R['OUT']; y4 = R['y4']; gid = R['gid']; n = len(y4)
S = {}


def ms(v):
    v = np.asarray(v, float) * 100
    return [float(np.nanmean(v)), float(np.nanstd(v))]


for task in ['AB_CD', 'ABCD']:
    K = 2 if task == 'AB_CD' else 4
    y = (y4 >= 2).astype(int) if K == 2 else y4
    res = OUT[task]
    keys = [k for k in res[0] if k not in ('run', 'fold', 'te', 'p') and not k.startswith('pi_')]
    fold = {k: ms([r[k] for r in res]) for k in keys}
    init = {k: ms([r[k] for r in OUT[task + '_init']]) for k in ['acc', 'bacc', 'auc', 'f1w', 'f1m', 'mcc']}
    # pooled OOF per run
    runs = sorted(set(r['run'] for r in res))
    oof = np.zeros((len(runs), n, K))
    for r in res:
        oof[r['run'], r['te']] = r['p']
    pooled = [metrics(y, oof[i], K) for i in range(len(runs))]
    pk = {k: ms([p[k] for p in pooled]) for k in pooled[0]}
    pk_ci = {k: [float(np.percentile([100 * p[k] for p in pooled], 2.5)), float(np.percentile([100 * p[k] for p in pooled], 97.5))] for k in pooled[0]}
    cms = np.array([confusion_matrix(y, oof[i].argmax(1), labels=list(range(K))) for i in range(len(runs))])
    cmn = cms / cms.sum(2, keepdims=True)
    # calibration on pooled OOF
    brier = []; ec = []
    for i in range(len(runs)):
        oh = np.eye(K)[y]
        brier.append(np.mean(((oof[i] - oh) ** 2).sum(1)) / (1 if K > 2 else 2))
        ec.append(ece(y, oof[i]))
    # majority baseline (predict majority class of training data = CD / C)
    maj = metrics(y, np.eye(K)[np.full(n, 1 if K == 2 else 2)], K)
    # permutation importance
    pi = {f'M{j+1}': {'auc': ms([r[f'pi_auc_{j}'] for r in res]), 'bacc': ms([r[f'pi_bacc_{j}'] for r in res])} for j in range(4)}
    # cluster bootstrap CI (women) on OOF of first 20 runs
    rng = np.random.default_rng(11)
    ug, inv = np.unique(gid, return_inverse=True)
    members = [np.where(inv == j)[0] for j in range(len(ug))]
    lo = {'bacc': [], 'auc': [], 'acc': []}; hi = {'bacc': [], 'auc': [], 'acc': []}
    for i in range(20):
        bs = {'bacc': [], 'auc': [], 'acc': []}
        for b in range(500):
            sel = np.concatenate([members[j] for j in rng.integers(0, len(ug), len(ug))])
            yy = y[sel]; pp = oof[i][sel]
            bs['acc'].append(accuracy_score(yy, pp.argmax(1))); bs['bacc'].append(balanced_accuracy_score(yy, pp.argmax(1)))
            bs['auc'].append(roc_auc_score(yy, pp[:, 1]) if K == 2 else ovr_auc(yy, pp, K))
        for k in bs:
            lo[k].append(np.percentile(bs[k], 2.5) * 100); hi[k].append(np.percentile(bs[k], 97.5) * 100)
    boot = {k: [float(np.mean(lo[k])), float(np.mean(hi[k]))] for k in lo}
    S[task] = dict(fold=fold, init=init, pooled=pk, pooled_range=pk_ci, cm_mean=cms.mean(0).tolist(), cm_sd=cms.std(0).tolist(),
                   cmn_mean=(100 * cmn.mean(0)).tolist(), cmn_sd=(100 * cmn.std(0)).tolist(),
                   brier=ms(brier), ece=ms(ec), majority={k: float(100 * v) for k, v in maj.items()}, perm=pi, boot=boot,
                   n=int(n), counts=np.bincount(y).tolist())
    np.save(f'results/oof_{task}.npy', oof.astype(np.float32))

json.dump(S, open('results/summary_main.json', 'w'), indent=1)
for task in S:
    s = S[task]
    print('=====', task, 'n', s['n'], s['counts'])
    print('fold-level:', {k: '%.2f±%.2f' % tuple(v) for k, v in s['fold'].items() if not k.startswith(('youden', 'spec80')) or k.endswith(('sens', 'spec', 'bacc'))})
    print('init-only :', {k: '%.2f±%.2f' % tuple(v) for k, v in s['init'].items()})
    print('pooled    :', {k: '%.2f±%.2f' % tuple(v) for k, v in s['pooled'].items()})
    print('boot CI   :', s['boot'])
    print('majority  :', {k: round(v, 2) for k, v in s['majority'].items()})
    print('brier', s['brier'], 'ece', s['ece'])
    print('cm mean\n', np.round(s['cm_mean'], 1)); print('cm row% \n', np.round(s['cmn_mean'], 1), '\n', np.round(s['cmn_sd'], 1))
    print('perm imp:', {k: ('%.2f' % v['auc'][0], '%.2f' % v['bacc'][0]) for k, v in s['perm'].items()})

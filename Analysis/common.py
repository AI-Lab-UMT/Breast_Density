import os
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import load_markers, make_groups, load_poly
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             roc_auc_score, average_precision_score, cohen_kappa_score, confusion_matrix,
                             precision_score, recall_score)

MARK = ['M1', 'M2', 'M3', 'M4']


def dataset():
    """Patient-level dataset: 7,587 images, 3,793 women (discordant women excluded)."""
    d = load_markers()
    gid, disc = make_groups(d)
    p = load_poly()
    # attach bimodality alternatives / ROI size (same row order within each density class)
    for c in ['HBM', 'BI', 'SBC', 'HDT', 'size_roi2', 'size_polygon_roi2']:
        d[c + '_poly'] = np.nan
    for k, c in enumerate('ABCD'):
        ix = np.where(d.cls.values == k)[0]
        q = p[p.Density == c]
        for col in ['HBM', 'BI', 'SBC', 'HDT', 'size_roi2', 'size_polygon_roi2']:
            d.loc[ix, col + '_poly'] = q[col].values
    d['gid'] = gid
    d['disc'] = disc
    keep = ~disc
    return d[keep].reset_index(drop=True), d


def folds(y4, groups, run):
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=run).split(np.zeros(len(y4)), y4, groups))


def scale(Xtr, Xall):
    mu = Xtr.mean(0); sd = Xtr.std(0)
    return (Xall - mu) / sd


def ovr_auc(y, P, K):
    return np.mean([roc_auc_score(y == c, P[:, c]) for c in range(K)])


def ovr_ap(y, P, K):
    return np.mean([average_precision_score(y == c, P[:, c]) for c in range(K)])


def ece(y, P, bins=15):
    conf = P.max(1); pred = P.argmax(1); acc = (pred == y)
    e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def metrics(y, P, K, yp=None):
    """y: true labels; P: probabilities (n,K) (or scores); yp: optional predicted labels."""
    if yp is None:
        yp = P.argmax(1)
    r = dict(acc=accuracy_score(y, yp), bacc=balanced_accuracy_score(y, yp),
             f1w=f1_score(y, yp, average='weighted', zero_division=0),
             f1m=f1_score(y, yp, average='macro', zero_division=0),
             mcc=matthews_corrcoef(y, yp))
    if K == 2:
        r['auc'] = roc_auc_score(y, P[:, 1])
        r['ap_ab'] = average_precision_score(y == 0, P[:, 0])   # minority (non-dense) as positive
        r['ap_cd'] = average_precision_score(y == 1, P[:, 1])
        tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
        r['sens'] = tp / (tp + fn); r['spec'] = tn / (tn + fp)
        r['ppv'] = tp / (tp + fp) if tp + fp else np.nan; r['npv'] = tn / (tn + fn) if tn + fn else np.nan
    else:
        r['auc'] = ovr_auc(y, P, K); r['ap'] = ovr_ap(y, P, K)
        r['qwk'] = cohen_kappa_score(y, yp, weights='quadratic')
        cm = confusion_matrix(y, yp, labels=list(range(K)))
        for c in range(K):
            tp = cm[c, c]; fn = cm[c].sum() - tp; fp = cm[:, c].sum() - tp; tn = cm.sum() - tp - fn - fp
            r[f'rec{c}'] = tp / (tp + fn) if tp + fn else np.nan
            r[f'prec{c}'] = tp / (tp + fp) if tp + fp else np.nan
            r[f'spec{c}'] = tn / (tn + fp) if tn + fp else np.nan
    return r

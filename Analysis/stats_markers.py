import os
"""Marker statistics accounting for bilateral correlation: GEE pairwise contrasts (Holm-adjusted),
Cliff's delta with patient-level cluster-bootstrap CIs, Kruskal-Wallis epsilon^2, Spearman rho,
univariate AUCs, comparison with alternative bimodality metrics, ROI-size confounding."""
import sys, json, itertools, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')
from common import *
from scipy import stats
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

D, Dall = dataset()
g = D.gid.values; ug, inv = np.unique(g, return_inverse=True)
members = [np.where(inv == j)[0] for j in range(len(ug))]
rng = np.random.default_rng(3)
B = 1000
boots = [np.concatenate([members[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(B)]
OUT = {}


def cliff(a, b):
    u = stats.mannwhitneyu(a, b, alternative='two-sided').statistic
    return 2 * u / (len(a) * len(b)) - 1


def auc_dir(score, ybin):
    a = roc_auc_score(ybin, score)
    return max(a, 1 - a), (1 if a >= 0.5 else -1)


def cluster_ci(fun):
    vals = [fun(idx) for idx in boots]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


pairs = list(itertools.combinations(range(4), 2))
L = 'ABCD'
gee_p = {}; deltas = {}
for mk in MARK:
    df = pd.DataFrame({'v': D[mk].values, 'c': pd.Categorical(D.cls.values), 'g': g})
    mod = smf.gee('v ~ C(c)', groups='g', data=df, cov_struct=sm.cov_struct.Exchangeable(), family=sm.families.Gaussian()).fit()
    names = mod.params.index.tolist()
    for (a, b) in pairs:
        L_ = np.zeros(len(names))
        if a > 0: L_[names.index(f'C(c)[T.{a}]')] -= 1
        if b > 0: L_[names.index(f'C(c)[T.{b}]')] += 1
        t = mod.t_test(L_)
        gee_p[(mk, a, b)] = float(np.asarray(t.pvalue).ravel()[0])
        xa = D[mk].values[D.cls.values == a]; xb = D[mk].values[D.cls.values == b]
        dl = cliff(xb, xa)  # positive: b > a
        ci = cluster_ci(lambda idx, a=a, b=b, mk=mk: cliff(D[mk].values[idx][D.cls.values[idx] == b], D[mk].values[idx][D.cls.values[idx] == a]))
        deltas[(mk, a, b)] = (float(dl), ci)
    OUT[f'gee_rho_{mk}'] = float(mod.cov_struct.dep_params)
keys = list(gee_p)
adj = multipletests([gee_p[k] for k in keys], method='holm')[1]
OUT['pairwise'] = [dict(marker=k[0], a=L[k[1]], b=L[k[2]], p_gee=gee_p[k], p_holm=float(pa), delta=deltas[k][0], delta_ci=deltas[k][1])
                   for k, pa in zip(keys, adj)]
# global measures
yb = (D.cls.values >= 2).astype(int)
glob = {}
for mk in MARK + ['HBM_poly', 'BI_poly', 'SBC_poly', 'HDT_poly']:
    x = D[mk].values
    H = stats.kruskal(*[x[D.cls.values == c] for c in range(4)]).statistic
    eps2 = (H - 4 + 1) / (len(x) - 4)
    rho = stats.spearmanr(x, D.cls.values).statistic
    rho_ci = cluster_ci(lambda idx, x=x: stats.spearmanr(x[idx], D.cls.values[idx]).statistic)
    a, sgn = auc_dir(x, yb)
    a_ci = cluster_ci(lambda idx, x=x, sgn=sgn: roc_auc_score(yb[idx], sgn * x[idx]))
    glob[mk] = dict(eps2=float(eps2), rho=float(rho), rho_ci=rho_ci, auc_abcd=float(a), auc_ci=a_ci, direction=sgn)
OUT['global'] = glob
# uniform boundary: share of images with HBM >= 0.5 (uniform distribution value)
OUT['hbm_ge_05'] = {L[c]: float((D.M1.values[D.cls.values == c] >= 0.5).mean()) for c in range(4)}
OUT['hbm_ge_05_all'] = float((D.M1.values >= 0.5).mean())
OUT['hbm_quant'] = {L[c]: [float(q) for q in np.percentile(D.M1.values[D.cls.values == c], [5, 50, 95])] for c in range(4)}
# ROI-size confounding (log polygon area) -- rank-based partial correlations
lr = np.log(D['size_polygon_roi2_poly'].values)
def partial_spearman(x, yv, z):
    rx, ry, rz = [stats.rankdata(v) for v in (x, yv, z)]
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz); ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return stats.pearsonr(ex, ey).statistic
conf = {'roi_vs_density_rho': float(stats.spearmanr(lr, D.cls.values).statistic),
        'roi_auc_abcd': float(auc_dir(lr, yb)[0])}
for mk in MARK:
    conf[mk] = dict(rho_with_roi=float(stats.spearmanr(D[mk].values, lr).statistic),
                    rho_density=float(stats.spearmanr(D[mk].values, D.cls.values).statistic),
                    partial_rho_density_given_roi=float(partial_spearman(D[mk].values, D.cls.values, lr)),
                    partial_rho_density_given_roi_age=None)
    # also control age
    rx = stats.rankdata(D[mk].values); ry = stats.rankdata(D.cls.values)
    Z = np.c_[np.ones(len(D)), stats.rankdata(lr), stats.rankdata(D.age.values)]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]; ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    conf[mk]['partial_rho_density_given_roi_age'] = float(stats.pearsonr(ex, ey).statistic)
    # AUC within ROI-size tertiles
    tert = np.quantile(lr, [1 / 3, 2 / 3]); bins = np.digitize(lr, tert)
    conf[mk]['auc_within_roi_tertiles'] = [float(auc_dir(D[mk].values[bins == t], yb[bins == t])[0]) for t in range(3)]
OUT['roi_confounding'] = conf
# marker correlation matrix
OUT['marker_spearman'] = pd.DataFrame(D[MARK].values, columns=MARK).corr(method='spearman').round(3).to_dict()
json.dump(OUT, open('results/res_stats.json', 'w'), indent=1)
print(json.dumps({k: OUT[k] for k in ['global', 'hbm_ge_05', 'hbm_ge_05_all', 'hbm_quant', 'roi_confounding', 'marker_spearman']}, indent=1)[:6000])
for r in OUT['pairwise']:
    print(r['marker'], r['a'], r['b'], '%.1e' % r['p_holm'], '%.2f [%.2f,%.2f]' % (r['delta'], *r['delta_ci']))
print({k: v for k, v in OUT.items() if k.startswith('gee_rho')})

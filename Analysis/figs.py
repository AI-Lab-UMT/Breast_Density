import sys, json, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score
from common import dataset
FIG = 'results/figures'
import os; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'font.family': 'serif'})
C1, C2, C3, C4 = '#1f4e79', '#c55a11', '#548235', '#7f7f7f'

# ---------- Fig: HBM scale ----------
S = pd.DataFrame(json.load(open('results/res_hbm_synth.json')))
D, _ = dataset()
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
mix = S[S.family == '2-Gaussian mixture'].copy()
mix['d'] = mix.param.str.extract(r'd/sigma=([\d.]+)').astype(float); mix['w'] = mix.param.str.extract(r'w=([\d.]+)').astype(float)
for w, c, mk in [(0.5, C1, 'o'), (0.7, C2, 's'), (0.85, C3, '^')]:
    m = mix[mix.w == w].groupby('d').HBM.mean()
    uni = mix[(mix.w == w)].groupby('d').multimodal.first()
    ax[0].plot(m.index, m.values, '-', color=c, lw=1)
    ax[0].scatter(m.index[uni.values == 1], m.values[uni.values == 1], color=c, marker=mk, s=14, label=f'weights {w:.2f}/{1-w:.2f}')
    ax[0].scatter(m.index[uni.values == 0], m.values[uni.values == 0], facecolor='white', edgecolor=c, marker=mk, s=14)
for val, lab in [(0.307, 'Laplace'), (0.407, 'Gaussian'), (0.5, 'uniform')]:
    ax[0].axhline(val, color=C4, ls=':', lw=0.8); ax[0].text(8.1, val + 0.008, lab, fontsize=6.5, color='0.3', ha='right')
ax[0].set_xlabel(r'distance between the two modes ($d/\sigma$)'); ax[0].set_ylabel('HBM')
ax[0].set_title('(a) Two-Gaussian mixtures (open: unimodal density)')
ax[0].legend(loc='upper left', frameon=False); ax[0].set_ylim(0.25, 0.85)
data = [D.M1.values[D.cls.values == k] for k in range(4)]
bp = ax[1].boxplot(data, tick_labels=list('ABCD'), widths=0.5, showfliers=False, patch_artist=True)
for b in bp['boxes']: b.set_facecolor('#dbe5f1')
for val, lab in [(0.307, 'Laplace'), (0.407, 'Gaussian'), (0.5, 'uniform')]:
    ax[1].axhline(val, color=C4, ls=':', lw=0.8); ax[1].text(4.45, val + 0.006, lab, fontsize=6.5, color='0.3', ha='right')
ax[1].set_ylabel(r'HBM ($M_1$)'); ax[1].set_xlabel('BI-RADS density category'); ax[1].set_title('(b) Mammograms (MI subset, ROI$_2$)')
ax[1].set_ylim(0.25, 0.65)
plt.tight_layout(); plt.savefig(f'{FIG}/hbm_scale.pdf'); plt.close()

# ---------- Fig: boxplots of the 500 models ----------
M = json.load(open('results/summary_main.json'))
R = pickle.load(open('results/res_main.pkl', 'rb'))['OUT']
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
for a, task, title in [(ax[0], 'AB_CD', 'AB/CD'), (ax[1], 'ABCD', 'A/B/C/D')]:
    keys = ['acc', 'bacc', 'auc', 'f1w', 'f1m', 'mcc'] + (['qwk'] if task == 'ABCD' else ['sens', 'spec'])
    names = {'acc': 'Acc', 'bacc': 'BAcc', 'auc': 'AUC', 'f1w': 'F1$_w$', 'f1m': 'F1$_m$', 'mcc': 'MCC', 'qwk': r'$\kappa_q$', 'sens': 'Se', 'spec': 'Sp'}
    vals = [100 * np.array([r[k] for r in R[task]]) for k in keys]
    b = a.boxplot(vals, tick_labels=[names[k] for k in keys], widths=0.55, flierprops=dict(markersize=1.5), patch_artist=True)
    for bb in b['boxes']: bb.set_facecolor('#dbe5f1')
    a.set_title(f'{title}: 500 models (100 runs $\\times$ 5 patient-grouped folds)'); a.set_ylabel('%'); a.grid(axis='y', alpha=0.3)
plt.tight_layout(); plt.savefig(f'{FIG}/boxplots_500.pdf'); plt.close()

# ---------- Fig: confusion matrices ----------
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1, 1.6]))
for a, task, labs in [(ax[0], 'AB_CD', ['AB', 'CD']), (ax[1], 'ABCD', list('ABCD'))]:
    m = np.array(M[task]['cmn_mean']); s = np.array(M[task]['cmn_sd']); c = np.array(M[task]['cm_mean'])
    a.imshow(m, cmap='Blues', vmin=0, vmax=100)
    for i in range(len(labs)):
        for j in range(len(labs)):
            a.text(j, i, f'{m[i,j]:.1f}%\n$\\pm${s[i,j]:.1f}\n({c[i,j]:.0f})', ha='center', va='center', fontsize=6.3,
                   color='white' if m[i, j] > 60 else 'black')
    a.set_xticks(range(len(labs))); a.set_xticklabels(labs); a.set_yticks(range(len(labs))); a.set_yticklabels(labs)
    a.set_xlabel('predicted'); a.set_ylabel('reference')
    a.set_title(f"{'AB/CD' if task=='AB_CD' else 'A/B/C/D'} (n = {M[task]['n']} images)")
plt.tight_layout(); plt.savefig(f'{FIG}/confusion.pdf'); plt.close()

# ---------- Fig: ROC / PR / reliability (AB/CD) ----------
oof = np.load('results/oof_AB_CD.npy'); y = (D.cls.values >= 2).astype(int)
Cal = json.load(open('results/res_calib.json'))
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.35))
grid = np.linspace(0, 1, 201); tprs = []; precs = []
for r in range(oof.shape[0]):
    f, t, _ = roc_curve(y, oof[r][:, 1]); tprs.append(np.interp(grid, f, t))
    p, rc, _ = precision_recall_curve(y == 0, oof[r][:, 0]); precs.append(np.interp(grid, rc[::-1], p[::-1]))
tm = np.mean(tprs, 0); ts = np.std(tprs, 0)
ax[0].plot(grid, tm, color=C1, lw=1.2); ax[0].fill_between(grid, tm - ts, tm + ts, color=C1, alpha=0.2)
ax[0].plot([0, 1], [0, 1], ':', color=C4, lw=0.8)
fm = M['AB_CD']['fold']
pts = [('default (0.5)', 1 - fm['spec'][0] / 100, fm['sens'][0] / 100, 'o'), ('Youden (training folds)', 1 - fm['youden_spec'][0] / 100, fm['youden_sens'][0] / 100, 's'),
       ('Sp$\\geq$0.80 (training folds)', 1 - fm['spec80_spec'][0] / 100, fm['spec80_sens'][0] / 100, '^')]
for lab, xx, yy, mk in pts:
    ax[0].scatter(xx, yy, marker=mk, s=18, color=C2, zorder=3, label=lab)
ax[0].set_xlabel('1 - specificity (AB)'); ax[0].set_ylabel('sensitivity (CD)'); ax[0].legend(loc='lower right', frameon=False, fontsize=6)
ax[0].set_title('(a) ROC, mean $\\pm$ SD over 100 runs')
pm = np.mean(precs, 0); ps = np.std(precs, 0)
ax[1].plot(grid, pm, color=C1, lw=1.2); ax[1].fill_between(grid, pm - ps, pm + ps, color=C1, alpha=0.2)
ax[1].axhline((y == 0).mean(), ls=':', color=C4, lw=0.8); ax[1].text(0.98, (y == 0).mean() + 0.02, 'prevalence of AB', ha='right', fontsize=6.5, color='0.3')
ax[1].set_xlabel('recall (AB)'); ax[1].set_ylabel('precision (AB)'); ax[1].set_title('(b) Precision-recall, AB as positive class')
for key, c, lab in [('rel_raw', C2, 'network output'), ('rel_cal', C1, 'cross-fitted Platt')]:
    pts = np.array(Cal['AB_CD'][key])
    ax[2].plot(pts[:, 0], pts[:, 1], '-o', color=c, ms=2.5, lw=1, label=lab)
ax[2].plot([0, 1], [0, 1], ':', color=C4, lw=0.8); ax[2].set_xlabel('predicted P(CD)'); ax[2].set_ylabel('observed fraction CD')
ax[2].legend(loc='upper left', frameon=False); ax[2].set_title('(c) Reliability (run 1)')
plt.tight_layout(); plt.savefig(f'{FIG}/roc_pr_calib.pdf'); plt.close()
print('figures written')

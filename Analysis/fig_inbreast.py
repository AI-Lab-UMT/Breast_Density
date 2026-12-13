import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
cm4 = np.array([[16, 4, 0, 0], [6, 14, 0, 2], [1, 4, 9, 1], [1, 0, 0, 3]])  # counts of the first version (left panel)
cm2 = np.array([[cm4[:2, :2].sum(), cm4[:2, 2:].sum()], [cm4[2:, :2].sum(), cm4[2:, 2:].sum()]])
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
for a, cm, labs, title in [(ax[0], cm4, list('ABCD'), 'A/B/C/D'), (ax[1], cm2, ['AB', 'CD'], 'AB/CD (merged A+B, C+D)')]:
    pct = 100 * cm / cm.sum(1, keepdims=True)
    a.imshow(pct, cmap='Blues', vmin=0, vmax=100)
    for i in range(len(labs)):
        for j in range(len(labs)):
            a.text(j, i, f'{cm[i,j]}\n({pct[i,j]:.1f}%)', ha='center', va='center', fontsize=7.5, color='white' if pct[i, j] > 60 else 'black')
    a.set_xticks(range(len(labs))); a.set_xticklabels(labs); a.set_yticks(range(len(labs))); a.set_yticklabels(labs)
    a.set_xlabel('predicted'); a.set_ylabel('reference')
    a.set_title(f'{title}\nN = {cm.sum()}, accuracy = {100*np.trace(cm)/cm.sum():.1f}%')
plt.tight_layout(); plt.savefig('results/figures/inbreast_confusion.pdf'); print(cm2, np.trace(cm2) / cm2.sum())

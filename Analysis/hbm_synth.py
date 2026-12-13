"""Synthetic validation of HBM against established bimodality measures (Sarle BC, Wang BI, Hartigan dip, Otsu eta*).
HBM is computed exactly as in the paper's code: L1 quantization error on grey levels 1..255,
one-level optimum (weighted median) vs exhaustive two-level optimum with nearest-neighbour boundary."""
import numpy as np, json, sys
from scipy import stats
from sklearn.mixture import GaussianMixture
from sklearn.metrics import roc_auc_score
import diptest

V = np.arange(1, 256)


def hist_from_samples(x):
    x = np.clip(np.round(x), 1, 255).astype(int)
    return np.bincount(x, minlength=256)[1:256].astype(float)  # counts for values 1..255


def hbm(h):
    n = h; v = V.astype(float)
    cN = np.concatenate([[0], np.cumsum(n)]); cS = np.concatenate([[0], np.cumsum(n * v)])
    def N(a, b):  # inclusive value range a..b (1-based values), vectorized; empty if a>b
        a = np.asarray(a); b = np.asarray(b)
        return np.where(b >= a, cN[np.clip(b, 0, 255)] - cN[np.clip(a - 1, 0, 255)], 0.0)
    def S(a, b):
        a = np.asarray(a); b = np.asarray(b)
        return np.where(b >= a, cS[np.clip(b, 0, 255)] - cS[np.clip(a - 1, 0, 255)], 0.0)
    # one level: q in 0..253 as in the original code
    q = np.arange(0, 254)
    E1 = (q * N(1, q) - S(1, q)) + (S(q + 1, 255) - q * N(q + 1, 255))
    E1 = E1.min()
    q1, q2 = np.meshgrid(V, V, indexing='ij')
    m = q1 < q2
    q1 = q1[m]; q2 = q2[m]; b = (q1 + q2) // 2
    left = (q1 * N(1, q1) - S(1, q1)) + (S(q1 + 1, b) - q1 * N(q1 + 1, b))
    right = (q2 * N(b + 1, q2) - S(b + 1, q2)) + (S(q2 + 1, 255) - q2 * N(q2 + 1, 255))
    E2 = (left + right).min()
    return (E1 - E2) / E1


def hbm_bruteforce(h):  # direct port of the published brute-force code (slow; for verification only)
    H = list(zip(V, h))
    E1 = min(sum(abs(v - q) * nv for v, nv in H) for q in range(0, len(V) - 1))
    best = np.inf
    for i in range(len(V) - 1):
        for j in range(i + 1, len(V)):
            a, c = V[i], V[j]; vm = (a + c) // 2
            e = sum(abs(v - a) * nv for v, nv in H if v <= vm) + sum(abs(v - c) * nv for v, nv in H if v > vm)
            best = min(best, e)
    return (E1 - best) / E1


def sarle_bc(x):
    n = len(x); g = stats.skew(x, bias=False); k = stats.kurtosis(x, bias=False)
    return (g ** 2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))


def wang_bi(x, rng):
    xs = rng.choice(x, min(len(x), 5000), replace=False).reshape(-1, 1)
    gm = GaussianMixture(2, covariance_type='tied', random_state=0, n_init=3).fit(xs)
    mu = gm.means_.ravel(); p = gm.weights_[0]; sd = np.sqrt(gm.covariances_.ravel()[0])
    return np.sqrt(p * (1 - p)) * abs(mu[0] - mu[1]) / sd


def dip(x, rng):
    xs = rng.choice(x, min(len(x), 20000), replace=False)
    return diptest.dipstat(xs)


def otsu_eta(h):
    p = h / h.sum(); v = V.astype(float)
    w0 = np.cumsum(p); mu = np.cumsum(p * v); mt = mu[-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        sb = (mt * w0 - mu) ** 2 / (w0 * (1 - w0))
    sb[~np.isfinite(sb)] = 0
    st = (p * (v - mt) ** 2).sum()
    return sb.max() / st


def n_modes_mixture(mus, sds, ws):
    grid = np.linspace(-100, 400, 20001)
    f = sum(w * stats.norm.pdf(grid, m, s) for m, s, w in zip(mus, sds, ws))
    return int(((f[1:-1] > f[:-2]) & (f[1:-1] > f[2:])).sum())


def configs():
    C = []
    for s in [8, 15, 25, 40]: C.append(('Gaussian', f'sigma={s}', lambda r, s=s: r.normal(128, s, NS), 0))
    for b in [6, 12, 20, 30]: C.append(('Laplace', f'b={b}', lambda r, b=b: r.laplace(128, b, NS), 0))
    for s in [10, 20]: C.append(('Student t3', f'scale={s}', lambda r, s=s: 128 + s * r.standard_t(3, NS), 0))
    for w in [40, 80, 160, 254]: C.append(('Uniform', f'width={w}', lambda r, w=w: r.uniform(128 - w / 2, 128 + w / 2, NS), 0))
    C.append(('Triangular', 'width=200', lambda r: r.triangular(28, 128, 228, NS), 0))
    for k in [1.5, 3, 6]: C.append(('Gamma', f'k={k}', lambda r, k=k: 20 + r.gamma(k, 60 / k, NS), 0))
    for s in [0.3, 0.6]: C.append(('Log-normal', f'sigma={s}', lambda r, s=s: 20 + 60 * r.lognormal(0, s, NS), 0))
    C.append(('Beta(2,5)', '', lambda r: 1 + 254 * r.beta(2, 5, NS), 0))
    sd = 15
    for dd in [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]:
        for w in [0.5, 0.7, 0.85]:
            mus = [128 - dd * sd / 2, 128 + dd * sd / 2]
            lab = int(n_modes_mixture(mus, [sd, sd], [w, 1 - w]) >= 2)
            C.append(('2-Gaussian mixture', f'd/sigma={dd},w={w}',
                      lambda r, mus=mus, w=w: np.where(r.random(NS) < w, r.normal(mus[0], sd, NS), r.normal(mus[1], sd, NS)), lab))
    for dd in [2.5, 3.5, 5]:
        sd3 = 12; mus = [128 - dd * sd3, 128, 128 + dd * sd3]
        lab = int(n_modes_mixture(mus, [sd3] * 3, [1 / 3] * 3) >= 2)
        C.append(('3-Gaussian mixture', f'd/sigma={dd}', lambda r, mus=mus, sd3=sd3: r.normal(np.array(mus)[r.integers(0, 3, NS)], sd3), lab))
    return C


NS = 50_000
if __name__ == '__main__':
    rng0 = np.random.default_rng(0)
    # verification of the vectorised HBM against the published brute force
    errs = []
    for t in range(5):
        h = hist_from_samples(np.concatenate([rng0.normal(80, 20, 3000), rng0.normal(170, 25, 2000)]))
        errs.append(abs(hbm(h) - hbm_bruteforce(h)))
    print('max |HBM_vectorised - HBM_bruteforce| =', max(errs), flush=True)
    rows = []
    for fam, par, gen, lab in configs():
        for rep in range(20):
            r = np.random.default_rng(1000 * len(rows) + rep)
            x = np.clip(gen(r), 1, 255)
            h = hist_from_samples(x)
            xr = np.clip(np.round(x), 1, 255)
            rows.append(dict(family=fam, param=par, multimodal=lab, rep=rep, HBM=hbm(h), SBC=sarle_bc(xr),
                             BI=wang_bi(xr, r), DIP=dip(xr, r), OTSU=otsu_eta(h)))
        print(fam, par, lab, np.mean([q['HBM'] for q in rows[-20:]]).round(3), flush=True)
    json.dump(rows, open('results/res_hbm_synth.json', 'w'))
    import pandas as pd
    df = pd.DataFrame(rows)
    print('AUC unimodal vs multimodal:', {m: round(roc_auc_score(df.multimodal, df[m]), 3) for m in ['HBM', 'SBC', 'BI', 'DIP', 'OTSU']})
    print('max HBM among unimodal: %.3f' % df[df.multimodal == 0].HBM.max())

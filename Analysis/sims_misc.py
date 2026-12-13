import os
"""(a) Replication of the HBM size-sensitivity simulation (Table 3 units),
(b) finite-sample bias of the plug-in Shannon entropy, (c) timing of marker computation and network."""
import sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hbm_synth import hbm
from load import load_poly
OUT = {}
rng = np.random.default_rng(5)

# ---------- (a) HBM size sensitivity, uniform distribution over [0,256) as in the paper ----------
Ns = np.arange(10_000, 1_000_001, 10_000)
mrd_range_mean, mrd_dev_mean = [], []
for N in Ns[::3]:  # every third N (34 values) for speed
    vals = []
    for t in range(100):
        x = rng.integers(0, 256, N)
        h = np.bincount(np.clip(x, 1, 255), minlength=256)[1:256].astype(float)
        vals.append(hbm(h))
    vals = np.array(vals)
    mrd_range_mean.append((vals.max() - vals.min()) / vals.mean())   # (max-min)/mean
    mrd_dev_mean.append(np.abs(vals - vals.mean()).max() / vals.mean())  # max |v-mean|/mean
OUT['mrd_uniform'] = dict(range_over_mean=[float(np.mean(mrd_range_mean)), float(np.std(mrd_range_mean))],
                          maxdev_over_mean=[float(np.mean(mrd_dev_mean)), float(np.std(mrd_dev_mean))])
print('MRD uniform (fraction):', OUT['mrd_uniform'], flush=True)

# ---------- (b) entropy bias ----------
def plugin_H(counts):
    p = counts[counts > 0] / counts.sum()
    return -(p * np.log2(p)).sum()
bias = {}
for name, w, pgen in [('uniform', 128, None), ('peaked', 128, 'geom')]:
    if pgen is None:
        p = np.ones(w) / w
    else:
        p = 0.96 ** np.arange(w); p /= p.sum()
    Htrue = -(p * np.log2(p)).sum()
    for N in [1_000, 10_000, 40_000, 100_000, 1_000_000]:
        est = [plugin_H(rng.multinomial(N, p)) for _ in range(200)]
        bias[f'{name}_w{w}_N{N}'] = dict(Htrue=float(Htrue), bias=float(np.mean(est) - Htrue), sd=float(np.std(est)),
                                         miller=float(-(np.count_nonzero(p) - 1) / (2 * N * np.log(2))))
OUT['entropy_bias'] = bias
P = load_poly()
OUT['roi2_pixels_min_downsampled'] = int(P.size_polygon_roi2.min())
OUT['roi2_pixels_median_downsampled'] = int(P.size_polygon_roi2.median())
print('entropy bias:', {k: round(v['bias'], 5) for k, v in bias.items()}, OUT['roi2_pixels_min_downsampled'], flush=True)

# ---------- (c) timing ----------
h = np.bincount(np.clip(np.round(rng.normal(120, 35, 2_000_000)), 1, 255).astype(int), minlength=256)[1:256].astype(float)
t0 = time.perf_counter(); [hbm(h) for _ in range(50)]; t_hbm = (time.perf_counter() - t0) / 50
def entropies(h, q):
    v = np.arange(1, 256)
    def H(m):
        c = h[m]; c = c[c > 0]; p = c / c.sum(); return -(p * np.log2(p)).sum()
    return H(v <= q), H(v > q)
t0 = time.perf_counter(); [entropies(h, 120) for _ in range(2000)]; t_ent = (time.perf_counter() - t0) / 2000 * 3
img = rng.integers(0, 256, (3328, 4084), dtype=np.uint8)
t0 = time.perf_counter(); [np.bincount(img.ravel(), minlength=256) for _ in range(5)]; t_hist = (time.perf_counter() - t0) / 5
from mlp import train_many, predict
X = rng.normal(size=(6000, 4)); y = (rng.random(6000) < 0.9).astype(int)
t0 = time.perf_counter(); Pm = train_many(X, y, [np.arange(6000)], 2, [0]); t_train1 = time.perf_counter() - t0
Xt = rng.normal(size=(100_000, 4))
t0 = time.perf_counter(); predict(Pm, Xt, 0); t_inf = (time.perf_counter() - t0) / 100_000
x1 = Xt[:1]
t0 = time.perf_counter(); [predict(Pm, x1, 0) for _ in range(2000)]; t_inf1 = (time.perf_counter() - t0) / 2000
OUT['timing'] = dict(hbm_ms=t_hbm * 1e3, entropies_ms=t_ent * 1e3, histogram_full_image_ms=t_hist * 1e3,
                     train_one_model_s=t_train1, inference_batched_us_per_image=t_inf * 1e6, inference_single_us=t_inf1 * 1e6,
                     params_AB_CD=4 * 16 + 16 + 16 * 2 + 2, params_ABCD=4 * 16 + 16 + 16 * 4 + 4)
import platform, os
OUT['timing']['cpu'] = platform.processor() or platform.machine(); OUT['timing']['ncpu'] = os.cpu_count()
print('timing:', OUT['timing'], flush=True)
json.dump(OUT, open('results/res_misc.json', 'w'), indent=1)

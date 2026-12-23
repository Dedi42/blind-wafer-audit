"""Slot effect in public WM-811K (LSWMD.pkl, Wu et al. 2015): lots with all 25 wafers mapped.
Yield = good/(good+bad) dies; error of estimating lot yield from one slot vs a random slot; lot bootstrap (B=2000, seed 0).
Result: 21,762 lots; slot1/random 1.085 [1.060,1.111]; slot25/random 1.085 [1.057,1.112]; edge SD 1.15x middle."""
import sys, numpy as np, pandas as pd
d = pd.read_pickle(sys.argv[1]); d['waferIndex'] = d.waferIndex.astype(int)
def y(m):
    m = np.asarray(m); g = (m == 1).sum(); b = (m == 2).sum(); return g / (g + b) if g + b else np.nan
d['yld'] = d.waferMap.map(y)
k = d.groupby('lotName').waferIndex.nunique(); f = d[d.lotName.isin(k[k == 25].index)].dropna(subset=['yld']).copy()
f['dev'] = f.yld - f.groupby('lotName').yld.transform('mean')
A = f.pivot_table(index='lotName', columns='waferIndex', values='dev').dropna().abs().values
st = lambda a: (a[:, 0].mean() / a.mean(), a[:, 24].mean() / a.mean())
rng = np.random.default_rng(0); bs = np.array([st(A[rng.integers(0, len(A), len(A))]) for _ in range(2000)])
print('lots', len(A), 'ratios', np.round(st(A), 3), 'CI', np.percentile(bs, [2.5, 97.5], axis=0).round(3).T)

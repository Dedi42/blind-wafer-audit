"""Public-data part of the reviewer round-2 analyses (Section V-B).
(1) single fixed slot at each position vs a rotating single slot, same training size ("2.2 to 3.5 times", "0.35 to 0.63 um");
(2) per-lot gap of plan 1 against rotating, with a cluster t interval ("9 of 10 lots, 0.36 um, 0.19 to 0.53");
(3) SD of the etch depth over all wafers ("0.40 um").
Same random stream as the original analysis, so the numbers are identical.  usage: <bosch dir> <out json>"""
import sys, os, json
bdir, out = sys.argv[1:3]; sys.argv = [sys.argv[0], bdir]
cd = os.path.dirname(os.path.abspath(__file__)) + '/'
src = open(cd + 'blind_audit_bosch.py', encoding='utf-8').read(); exec(src[:src.index('for lab,plan')])
cm = open(cd + 'compare_methods_bosch.py', encoding='utf-8').read(); exec(cm[cm.index('def fold'):cm.index('res={}')])
from scipy import stats
res = {}
one = {}
for p in range(1, 11):
    S = np.isin(pos, (p,))
    if S.sum() < 6: continue
    e = np.abs(fold(S)[0] - y)
    one[p] = dict(reported=float(e[S].mean()), blind=float(e[~S].mean()), ratio=float(e[~S].mean() / e[S].mean()), n_train_per_fold=int(S.sum() - 1))
rot = []
for d in range(100):
    S = np.zeros(N, bool)
    for l in L: S[R.choice(np.where(lot == l)[0])] = True
    rot.append(np.abs(fold(S)[0] - y)[~S].mean())
res['single_slot'] = one; res['single_rotating'] = float(np.mean(rot))
S = np.isin(pos, (1,)); e1 = np.abs(fold(S)[0] - y); rl = {l: [] for l in L}
for d in range(100):
    S2 = np.zeros(N, bool)
    for l in L: S2[R.choice(np.where(lot == l)[0])] = True
    e2 = np.abs(fold(S2)[0] - y)
    for l in L: rl[l].append(e2[(lot == l) & ~S2].mean())
g = np.array([e1[(lot == l) & ~S].mean() - np.mean(rl[l]) for l in L]); m, se = g.mean(), g.std(ddof=1) / np.sqrt(len(g)); tq = stats.t.ppf(.975, len(g) - 1)
res['plan1_lot_gaps'] = dict(values=[float(v) for v in g], mean=float(m), t_ci=[float(m - tq * se), float(m + tq * se)], positive=int((g > 0).sum()))
res['depth_sd_um'] = float(np.std(y, ddof=1)); res['n_wafers'] = int(N); res['n_lots'] = int(len(L))
print(json.dumps(res, indent=1)); json.dump(res, open(out, 'w'), indent=1)

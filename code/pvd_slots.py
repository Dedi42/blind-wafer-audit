"""Where metrology falls by slot in the public PVD AlCu data set (Mevic, Laber, Krivic, Zenodo 10.5281/zenodo.23442538, v2).
usage: python -I pvd_slots.py <apc_spc_AlCu_inputs_outputs.csv> <out json>
Result in the paper: 5208 measured wafers, 2951 lots, 1 to 3 per lot; 99.9% in six of 25 slots."""
import sys, json, pandas as pd
d = pd.read_csv(sys.argv[1], sep=';', skiprows=1, low_memory=False)   # first line holds the table name
d = d[d['mean_thickness'].notna()]
per_lot = d.groupby('lot').size(); sc = d.slot.value_counts()
top6 = sc.nlargest(6)
res = dict(wafers=int(len(d)), lots=int(d.lot.nunique()), wafers_per_lot=per_lot.value_counts().sort_index().to_dict(),
           slot_counts={int(k): int(v) for k, v in sc.sort_index().items()},
           top6_slots=sorted(int(s) for s in top6.index), top6_share=float(top6.sum() / len(d)),
           period=[str(d.runstart.min()), str(d.runstart.max())])
res['wafers_per_lot'] = {int(k): int(v) for k, v in res['wafers_per_lot'].items()}
print(res); json.dump(res, open(sys.argv[2], 'w'), indent=1)

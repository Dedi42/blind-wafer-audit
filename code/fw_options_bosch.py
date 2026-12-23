"""How to treat the first wafer in VM training, public data. Blind wafers = positions not in the plan.
A: as is. B: first-wafer indicator as input. C: first wafer left out of training (separate model for slot 1; blind wafers use the rest).
D: first wafer down-weighted to the share of wafers it stands for. usage: <bosch dir> <out json>"""
import sys,json; bdir,out=sys.argv[1],sys.argv[2]; sys.argv=[sys.argv[0],bdir]
src=open(__file__.replace('fw_options_bosch','blind_audit_bosch'),encoding='utf-8').read(); exec(src[:src.index('for lab,plan')])
X0=X.copy(); f1=(pos==1).astype(float)
def fit(tr,te,opt,plan):
    Z=np.c_[X0,f1] if opt=='B' else X0; sw=None
    if opt=='C': tr=tr[pos[tr]!=1]
    if opt=='D': k=len(plan); sw=np.where(pos[tr]==1,1/(10/k),1.0)   # slot 1 stands for 1 of 10 positions, others for the rest
    s=StandardScaler().fit(Z[tr]); return RidgeCV(np.logspace(0,5,16)).fit(np.clip(s.transform(Z[tr]),-4,4),y[tr],sample_weight=sw).predict(np.clip(s.transform(Z[te]),-4,4))
res={}
for lab,plan in [('1,10',(1,10)),('1,5,10',(1,5,10)),('1,4,10',(1,4,10)),('1,4,7,10',(1,4,7,10))]:
    S=np.isin(pos,plan); o=~S; E={}
    for opt in 'ABCD':
        P=np.full(N,np.nan)
        for l in L: P[lot==l]=fit(np.where((lot!=l)&S)[0],np.where(lot==l)[0],opt,plan)
        E[opt]=np.abs(P-y)
    r={}
    for opt in 'ABCD':
        d=np.array([E[opt][(lot==l)&o].mean()-E['A'][(lot==l)&o].mean() for l in L]); bs=[d[R.integers(0,10,10)].mean() for _ in range(4000)]
        r[opt]=dict(blind=float(E[opt][o].mean()),change_pct=float(100*(E[opt][o].mean()/E['A'][o].mean()-1)),ci=[float(np.quantile(bs,.025)),float(np.quantile(bs,.975))],better_lots=int((d<0).sum()))
    res[lab]=r; print(lab,{k:(round(v['blind'],3),round(v['change_pct'],1),v['better_lots']) for k,v in r.items()},flush=True)
json.dump(res,open(out,'w'),indent=1)

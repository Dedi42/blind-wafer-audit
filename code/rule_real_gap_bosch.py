"""The rule on REAL gaps: public data, fixed plans, ridge VM with lot-out folds.  Paired difference of a lot =
error of one blind wafer (drawn at random in the lot) minus the mean error of the routine wafers of that lot.  Lots are
resampled with replacement into 600-lot runs (1000 runs), NOT centred, so the gap is the plan's own.  Both the closed-form
EB sequence and the hedged sequence.  Also the lot-bootstrap interval of the blind/reported ratio (10 lots).
usage: <bosch dir> <out json>"""
import sys,os,json; bdir,out=sys.argv[1:3]; sys.argv=[sys.argv[0],bdir]
cd=os.path.dirname(os.path.abspath(__file__))+'/'; src=open(cd+'blind_audit_bosch.py',encoding='utf-8').read(); exec(src[:src.index('for lab,plan')])
cm=open(cd+'compare_methods_bosch.py',encoding='utf-8').read(); exec(cm[cm.index('def fold'):cm.index('res={}')])
rs=open(cd+'rule_net3.py',encoding='utf-8').read(); exec(rs[rs.index('ALPHA=.05'):rs.index('F=np.load')].replace("import os; CB=float(os.environ.get('CB','3'))","CB=3.0"))
RR=np.random.default_rng(11); res={}
for plan in ((1,),(1,10),(1,5,10),(3,6,8)):
    S=np.isin(pos,plan); e=np.abs(fold(S)[0]-y); o=~S; erep=e[S].mean()
    fl=[l for l in L if (S&(lot==l)).any() and (o&(lot==l)).any()]; pool={l:e[o&(lot==l)]-e[S&(lot==l)].mean() for l in fl}
    gap=float(np.mean([pool[l].mean() for l in fl])/erep)
    bt=[]
    for _ in range(2000):
        ls=RR.choice(fl,len(fl)); bt.append(np.concatenate([e[o&(lot==l)] for l in ls]).mean()/np.concatenate([e[S&(lot==l)] for l in ls]).mean())
    r=dict(E_rep=float(erep),E_blind=float(e[o].mean()),ratio=float(e[o].mean()/erep),ratio_ci=[float(np.quantile(bt,.025)),float(np.quantile(bt,.975))],
           lot_gap=gap,n_lots=len(fl))
    for rule in ('eb','hedged'):
        RULE=rule; oc=[];ks=[]
        for _ in range(1000):
            ls=RR.choice(fl,600); d=np.array([RR.choice(pool[l]) for l in ls]); a,k=run(d,erep); oc.append(a); ks.append(k)
        q={a:float(np.mean([x==a for x in oc])) for a in ('fail','supported','open')}
        dec=[k for a,k in zip(oc,ks) if a!='open']; q['median_lots']=float(np.median(dec)) if dec else None; r[rule]=q
    res[','.join(map(str,plan))]=r; print(plan,r,flush=True)
json.dump(res,open(out,'w'),indent=1)

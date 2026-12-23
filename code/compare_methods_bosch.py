"""Head-to-head: our audit against existing ways to (i) estimate the error on blind wafers and (ii) pick extra wafers to measure.
Public data, every wafer measured, lot-out folds, ridge VM model.
Estimators: reported error (standard VM validation); distance-based reliability (AVM GSI/RI idea: error regressed on
distance to training data); importance weighting; uncertainty sampling (measure the most distant blind wafer per lot);
random audit; balanced audit (ours).  Extra-wafer plans at equal cost: one more fixed middle slot (common practice),
uncertainty sampling, random audit, balanced audit.  usage: <bosch dir> <out json>"""
import sys,json; bdir,out=sys.argv[1],sys.argv[2]; sys.argv=[sys.argv[0],bdir]
src=open(__file__.replace('compare_methods_bosch','blind_audit_bosch'),encoding='utf-8').read(); exec(src[:src.index('for lab,plan')])
def fold(S):
    P=np.full(N,np.nan); Dd=np.full(N,np.nan)
    for l in L:
        tr=np.where((lot!=l)&S)[0]; te=np.where(lot==l)[0]; s=StandardScaler().fit(X[tr]); Ztr=np.clip(s.transform(X[tr]),-4,4); Zte=np.clip(s.transform(X[te]),-4,4)
        P[te]=RidgeCV(np.logspace(0,5,16)).fit(Ztr,y[tr]).predict(Zte); Dd[te]=np.sqrt((Zte**2).mean(1))
    return P,Dd
res={}
for fixed,extra in (((1,),5),((1,10),5),((1,5,10),3)):
    S=np.isin(pos,fixed); o=~S; P,Dd=fold(S); e=np.abs(P-y); true=e[o].mean()
    # IW weights
    Wm=np.full(N,np.nan)
    for l in L:
        tr=np.where(lot!=l)[0]; te=np.where(lot==l)[0]; Wm[te]=wts(clf(tr,(~S[tr]).astype(int),te),(~S[tr]).mean())
    b=np.polyfit(Dd[S],e[S],1)
    est={'Reported error':[e[S].mean()],'Distance reliability (GSI/RI)':[float(np.clip(np.polyval(b,Dd[o]),0,None).mean())],'Importance weighting':[(Wm[S]*e[S]).sum()/Wm[S].sum()]}
    blind_after={'Fixed plan only':[true]}
    Sx=S|np.isin(pos,(extra,)); blind_after[f'+ fixed slot {extra}']=[np.abs(fold(Sx)[0]-y)[~Sx].mean()]
    blind=[p for p in range(1,11) if p not in fixed]
    for mode in ('Uncertainty sampling','Random audit','Balanced audit (ours)'):
        E_,B_=[],[]
        for r in range(1 if mode.startswith('Unc') else 200):
            aud=np.zeros(N,bool); cyc=list(R.permutation(blind)); st=R.integers(len(cyc))
            for i,l in enumerate(R.permutation(L)):
                ix=np.where((lot==l)&o)[0]
                if mode.startswith('Unc'): aud[ix[np.argmax(Dd[ix])]]=True
                elif mode.startswith('Random'): aud[R.choice(ix)]=True
                else:
                    pick=next(p for p in [cyc[(st+i+j)%len(cyc)] for j in range(len(cyc))] if ((lot==l)&(pos==p)).any()); aud[np.where((lot==l)&(pos==pick))[0][0]]=True
            S2=S|aud; E_.append(e[aud].mean()); B_.append(np.abs(fold(S2)[0]-y)[~S2].mean())
        est[mode]=E_; blind_after[mode]=B_
    r=dict(true=float(true),estimators={k:dict(mean=float(np.mean(v)),abs_err=float(np.mean(np.abs(np.array(v)-true))),bias_pct=float(100*(np.mean(v)/true-1))) for k,v in est.items()},
           blind_after={k:float(np.mean(v)) for k,v in blind_after.items()})
    res[','.join(map(str,fixed))]=r
    print('\nfixed',fixed,'true blind',round(true,3)); [print(f'  est {k:32s} mean {v["mean"]:.3f} bias {v["bias_pct"]:+.0f}% abs err {v["abs_err"]:.3f}') for k,v in r['estimators'].items()]; [print(f'  blind after {k:28s} {v:.3f}') for k,v in r['blind_after'].items()]
json.dump(res,open(out,'w'),indent=1)

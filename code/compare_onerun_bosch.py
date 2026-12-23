"""All estimators of the blind error on ONE set of 200 draws (seed per draw), public data, lot-out folds, ridge VM.
Targets: E_blind (wafer-averaged blind error) and E_lot (mean over lots of the lot's blind error).
Without blind metrology: reported error, distance stand-in, importance weighting.
One wafer per lot: uncertainty pick (most distant blind wafer), active testing (IPW, prob ~ distance), random audit,
balanced audit, balanced audit weighted by the number of blind wafers per lot (targets E_blind), PPI (distance model
+ balanced-audit rectifier).  *_w: the same estimators with lots weighted by their number of blind wafers.  Also: blind error after adding the audit wafer to training, and after adding every
possible fixed slot (with the accuracy of the denser plan's reported error).  usage: <bosch dir> <out json>"""
import sys,os,json; bdir,out=sys.argv[1:3]; sys.argv=[sys.argv[0],bdir]
cd=os.path.dirname(os.path.abspath(__file__))+'/'; src=open(cd+'blind_audit_bosch.py',encoding='utf-8').read(); exec(src[:src.index('for lab,plan')])
cm=open(cd+'compare_methods_bosch.py',encoding='utf-8').read(); exec(cm[cm.index('def fold'):cm.index('res={}')])
DR=200; res={}
def picks(S,Dd,rg):
    """one draw: returns dict mode->(index array, weights) using one generator for all modes"""
    o=~S; blind=sorted(set(pos[o])); cyc=list(rg.permutation(blind)); st=rg.integers(len(cyc)); order=rg.permutation(L)
    out={'bal':[],'rand':[],'at':[],'atw':[]}
    for i,l in enumerate(order):
        ix=np.where((lot==l)&o)[0]
        if not len(ix): continue
        p=next(p for p in [cyc[(st+i+j)%len(cyc)] for j in range(len(cyc))] if ((lot==l)&(pos==p)&o).any())
        out['bal'].append(np.where((lot==l)&(pos==p))[0][0]); out['rand'].append(rg.choice(ix))
        q=Dd[ix]/Dd[ix].sum(); j=rg.choice(len(ix),p=q); out['at'].append(ix[j]); out['atw'].append(1/(len(ix)*q[j]))
    return {k:np.array(v) for k,v in out.items()}
for fixed in ((1,),(1,10),(1,5,10)):
    S=np.isin(pos,fixed); o=~S; P,Dd=fold(S); e=np.abs(P-y)
    Eb=e[o].mean(); lots_b=[l for l in L if (o&(lot==l)).any()]; El=np.mean([e[o&(lot==l)].mean() for l in lots_b])
    nb={l:(o&(lot==l)).sum() for l in L}
    Wm=np.full(N,np.nan)
    for l in L:
        tr=np.where(lot!=l)[0]; te=np.where(lot==l)[0]; Wm[te]=wts(clf(tr,(~S[tr]).astype(int),te),(~S[tr]).mean())
    b=np.polyfit(Dd[S],e[S],1); eh=np.clip(np.polyval(b,Dd),0,None); eh_lot=np.mean([eh[o&(lot==l)].mean() for l in lots_b])
    est={'reported':[e[S].mean()],'distance':[float(eh[o].mean())],'iw':[(Wm[S]*e[S]).sum()/Wm[S].sum()]}
    unc=np.array([np.where((lot==l)&o)[0][np.argmax(Dd[(lot==l)&o])] for l in lots_b]); est['uncertainty']=[e[unc].mean()]
    for k in ('at','rand','bal','bal_w','ppi','at_w','rand_w','ppi_w'): est[k]=[]
    after={'fixed only':Eb,'uncertainty':None}; aft={'rand':[],'bal':[]}
    for d in range(DR):
        pk=picks(S,Dd,np.random.default_rng(1000+d)); a=pk['bal']
        est['at'].append(float((e[pk['at']]*pk['atw']).mean())); est['rand'].append(e[pk['rand']].mean()); est['bal'].append(e[a].mean())
        w=np.array([nb[lot[i]] for i in a]); est['bal_w'].append(float((w*e[a]).sum()/w.sum()))
        est['ppi'].append(eh_lot+(e[a]-eh[a]).mean())
        wm=lambda ix,v:float((np.array([nb[lot[i]] for i in ix])*v).sum()/sum(nb[lot[i]] for i in ix))   # same lot-size weights for every estimator
        est['at_w'].append(wm(pk['at'],e[pk['at']]*pk['atw'])); est['rand_w'].append(wm(pk['rand'],e[pk['rand']])); est['ppi_w'].append(float(eh[o].mean())+wm(a,e[a]-eh[a]))
        for k in ('rand','bal'):
            S2=S.copy(); S2[pk[k]]=True; aft[k].append(np.abs(fold(S2)[0]-y)[~S2].mean())
    S2=S.copy(); S2[unc]=True; after['uncertainty']=float(np.abs(fold(S2)[0]-y)[~S2].mean())
    after.update({k:float(np.mean(v)) for k,v in aft.items()})
    added={}
    for p in sorted(set(pos[o])):
        Sx=S|(pos==p); ex=np.abs(fold(Sx)[0]-y); added[int(p)]=dict(blind=float(ex[~Sx].mean()),reported=float(ex[Sx].mean()))
    def sm(v):
        v=np.array(v,float); return dict(mean=float(v.mean()),sd=float(v.std()),bias_blind=float(100*(v.mean()/Eb-1)),bias_lot=float(100*(v.mean()/El-1)),
                                         abs_err_blind=float(np.mean(np.abs(v-Eb))),abs_err_lot=float(np.mean(np.abs(v-El))))
    r=dict(E_blind=float(Eb),E_lot=float(El),estimators={k:sm(v) for k,v in est.items()},blind_after=after,added_slot=added)
    res[','.join(map(str,fixed))]=r
    print('\n',fixed,'E_blind %.3f E_lot %.3f'%(Eb,El),flush=True)
    for k,v in r['estimators'].items(): print('  %-12s mean %.3f sd %.3f bias_b %+5.1f bias_l %+5.1f'%(k,v['mean'],v['sd'],v['bias_blind'],v['bias_lot']),flush=True)
    print('  after',{k:round(v,3) for k,v in after.items()}); print('  added',{p:(round(v['blind'],3),round(v['reported'],3)) for p,v in added.items()},flush=True)
json.dump(res,open(out,'w'),indent=1)

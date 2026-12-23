"""Public data, same draws as compare_onerun_bosch.py (balanced audit, seed 1000+d, 200 draws).
(A) Equal-cost replacement: one routine slot replaced by the balanced audit slot, including variants that keep slot 1
    (often the SPC/R2R slot); rotating plan of the same size (seed 5000+d).  Blind error after the audit wafer joins
    training, share of draws below the fixed plan, and the weighted-audit estimate against the reduced plan's blind error.
(B) Real RI and GSI (Cheng et al. AVM): RI = overlap of N(VM, s_VM) and N(PLS reference, s_PLS); GSI = regularized
    Mahalanobis distance to the training wafers divided by the number of components.  Thresholds from the held-out
    measured wafers (RI_T = 5th percentile, GSI_T = 95th percentile), so 5% of measured wafers are flagged by design.
    usage: <bosch dir> <out json>"""
import sys,os,json; bdir,out=sys.argv[1:3]; sys.argv=[sys.argv[0],bdir]
cd=os.path.dirname(os.path.abspath(__file__))+'/'; src=open(cd+'blind_audit_bosch.py',encoding='utf-8').read(); exec(src[:src.index('for lab,plan')])
cm=open(cd+'compare_methods_bosch.py',encoding='utf-8').read(); exec(cm[cm.index('def fold'):cm.index('res={}')])
from scipy.stats import norm,spearmanr; from sklearn.cross_decomposition import PLSRegression; from sklearn.decomposition import PCA
DR=200; res={}
def bal_pick(S,rg):
    o=~S; blind=sorted(set(pos[o])); cyc=list(rg.permutation(blind)); st=rg.integers(len(cyc)); a=[]
    for i,l in enumerate(rg.permutation(L)):
        if not ((lot==l)&o).any(): continue
        p=next(p for p in [cyc[(st+i+j)%len(cyc)] for j in range(len(cyc))] if ((lot==l)&(pos==p)&o).any())
        a.append(np.where((lot==l)&(pos==p))[0][0])
    return np.array(a)
def err(S): return np.abs(fold(S)[0]-y)
A={}
for base,keeps in (((1,10),((10,),(1,))),((1,5,10),((5,10),(1,5),(1,10)))):
    Sb=np.isin(pos,base); Eb=err(Sb)[~Sb].mean(); r={'fixed':float(Eb)}
    for keep in keeps:
        Sk=np.isin(pos,keep); ek=err(Sk); Ek=ek[~Sk].mean(); nb={l:((~Sk)&(lot==l)).sum() for l in L}; bl=[]; wv=[]
        for d in range(DR):
            a=bal_pick(Sk,np.random.default_rng(1000+d)); w=np.array([nb[lot[i]] for i in a]); wv.append((w*ek[a]).sum()/w.sum())
            S2=Sk.copy(); S2[a]=True; bl.append(err(S2)[~S2].mean())
        bl=np.array(bl); r['keep '+','.join(map(str,keep))]=dict(blind=float(bl.mean()),lower_share=float(np.mean(bl<Eb)),change=float(100*(bl.mean()/Eb-1)),
            weighted_bias=float(100*(np.mean(wv)/Ek-1)))
    ro=[]
    for d in range(DR):
        rg=np.random.default_rng(5000+d); S2=np.zeros(N,bool)
        for l in L:
            ix=np.where(lot==l)[0]; S2[rg.choice(ix,min(len(base),len(ix)),replace=False)]=True
        ro.append(err(S2)[~S2].mean())
    r['rotating']=float(np.mean(ro)); A[','.join(map(str,base))]=r; print('A',base,r,flush=True)
res['equal_cost']=A
B={}
for plan in ((1,),(1,10),(1,5,10)):
    S=np.isin(pos,plan); vm=np.full(N,np.nan); ref=np.full(N,np.nan); svm=np.full(N,np.nan); sref=np.full(N,np.nan); gsi=np.full(N,np.nan)
    for l in L:
        tr=np.where((lot!=l)&S)[0]; te=np.where(lot==l)[0]; s=StandardScaler().fit(X[tr]); Zt=np.clip(s.transform(X[tr]),-4,4); Ze=np.clip(s.transform(X[te]),-4,4)
        m=RidgeCV(np.logspace(0,5,16)).fit(Zt,y[tr]); vm[te]=m.predict(Ze); svm[te]=np.std(y[tr]-m.predict(Zt))
        k=min(5,len(tr)-1); p=PLSRegression(k).fit(Zt,y[tr]); ref[te]=p.predict(Ze).ravel(); sref[te]=np.std(y[tr]-p.predict(Zt).ravel())
        pc=PCA(.9).fit(Zt); Tt=pc.transform(Zt); Te=pc.transform(Ze); C=np.cov(Tt.T)+1e-6*np.eye(Tt.shape[1]); V=np.linalg.inv(C)
        z=Te-Tt.mean(0); gsi[te]=np.einsum('ij,jk,ik->i',z,V,z)/Tt.shape[1]
    x=np.linspace(-6,6,2401)*y.std()+y.mean()
    RI=np.trapz(np.minimum(norm.pdf(x[None],vm[:,None],svm[:,None]),norm.pdf(x[None],ref[:,None],sref[:,None])),x,axis=1)
    e=np.abs(vm-y); o=~S; Erep=e[S].mean(); RIT=np.quantile(RI[S],.05); GT=np.quantile(gsi[S],.95)
    fr=RI<RIT; fg=gsi>GT; hi=e>Erep
    from sklearn.metrics import roc_auc_score
    B[','.join(map(str,plan))]=dict(E_rep=float(Erep),E_blind=float(e[o].mean()),flag_RI=float(fr[o].mean()),flag_GSI=float(fg[o].mean()),
        flag_either=float((fr|fg)[o].mean()),
        err_flagged=float(e[o&(fr|fg)].mean()) if (o&(fr|fg)).any() else None,err_unflagged=float(e[o&~(fr|fg)].mean()) if (o&~(fr|fg)).any() else None,
        spearman_RI=float(spearmanr(-RI[o],e[o])[0]),spearman_GSI=float(spearmanr(gsi[o],e[o])[0]),
        auc_RI=float(roc_auc_score(hi[o],-RI[o])),auc_GSI=float(roc_auc_score(hi[o],gsi[o])),share_blind_above_Erep=float(hi[o].mean()))
    print('B',plan,{k:(round(v,3) if isinstance(v,float) else v) for k,v in B[','.join(map(str,plan))].items()},flush=True)
res['ri_gsi']=B
json.dump(res,open(out,'w'),indent=1)

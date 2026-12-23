"""All BOSCH results for the blind-wafer paper, one metric (mean absolute error over wafers, um), lot bootstrap CIs.
usage: <bosch dir> <out json>"""
import sys,json; bdir,out=sys.argv[1],sys.argv[2]; sys.argv=[sys.argv[0],bdir]
src=open(__file__.replace('blind_bosch_all','blind_audit_bosch'),encoding='utf-8').read(); exec(src[:src.index('for lab,plan')])
def run(S,sw=False):
    P=np.full(N,np.nan)
    for l in L:
        tr=np.where((lot!=l)&S)[0]; te=np.where(lot==l)[0]
        if sw: trall=np.where(lot!=l)[0]; p=clf(trall,(~S[trall]).astype(int),tr); P[te]=ridge(tr,te,wts(p,(~S[trall]).mean()))
        else: P[te]=ridge(tr,te)
    return P
def ci(fun,B=2000):
    v=[fun(R.choice(L,len(L))) for _ in range(B)]; return [float(np.quantile(v,.025)),float(np.quantile(v,.975))]
def lmask(ls): return np.concatenate([np.where(lot==l)[0] for l in ls])
res={'n_wafers':int(N),'n_lots':int(len(L)),'n_features':int(X.shape[1])}
# position profile: deviation from lot mean, in % of lot mean
dev=np.array([100*(y[i]/y[lot==lot[i]].mean()-1) for i in range(N)]); res['profile']={int(p):[float(dev[pos==p].mean()),float(dev[pos==p].std()/np.sqrt((pos==p).sum()))] for p in np.unique(pos)}
sl=[np.polyfit(pos[lot==l],y[lot==l],1)[0]/y[lot==l].mean()*100 for l in L]; res['slope_pct_per_wafer']=[float(np.mean(sl)),int((np.array(sl)<0).sum())]
res['plans']={}
for lab,plan in [('1',(1,)),('1,10',(1,10)),('1,5,10',(1,5,10)),('2,5,9',(2,5,9)),('3,6,8',(3,6,8))]:
    S=np.isin(pos,plan); o=~S; P=run(S); e=np.abs(P-y)
    pb=np.full(N,np.nan); Wm=np.full(N,np.nan)
    for l in L:
        tr=np.where(lot!=l)[0]; te=np.where(lot==l)[0]; pb[te]=clf(tr,(~S[tr]).astype(int),te); Wm[te]=wts(pb[te],(~S[tr]).mean())
    ew=np.abs(run(S,True)-y)
    G=[]
    for _ in range(200):
        T=np.zeros(N,bool)
        for l in L: ix=np.where(lot==l)[0]; T[R.choice(ix,S[ix].sum(),replace=False)]=True
        G.append(np.abs(run(T)-y))
    G=np.array(G); eg=G.mean(0)
    r=dict(reported=float(e[S].mean()),blind=float(e[o].mean()),blind_ci=ci(lambda ls:e[lmask(ls)][o[lmask(ls)]].mean()),
      bias=float((P-y)[o].mean()),auc=float(roc_auc_score(o,pb)),iw_estimate=float((Wm[S]*e[S]).sum()/Wm[S].sum()),iw_training=float(ew[o].mean()),
      rotating=float(eg[o].mean()),rot_gap_ci=ci(lambda ls:(e-eg)[lmask(ls)][o[lmask(ls)]].mean()),rot_better_lots=int(sum(eg[(lot==l)&o].mean()<e[(lot==l)&o].mean() for l in L)),
      per_pos={int(p):float(e[pos==p].mean()) for p in np.unique(pos)},per_pos_rot={int(p):float(eg[pos==p].mean()) for p in np.unique(pos)})
    res['plans'][lab]=r; print(lab,{k:v for k,v in r.items() if 'per_pos' not in k},flush=True)
res['audit']={}
for fixed,base in [((1,),(1,5)),((1,10),(1,5,10)),((1,10),(1,4,10)),((1,5,10),(1,4,7,10))]:
    Sb=np.isin(pos,base); eb=np.abs(run(Sb)-y); rs=[]
    for _ in range(200):
        S=np.isin(pos,fixed); aud=np.zeros(N,bool)
        for l in L: aud[R.choice(np.where((lot==l)&~S)[0])]=True
        S2=S|aud; e=np.abs(run(S2)-y); o=~S2&~Sb; rs.append([e[o].mean(),eb[o].mean(),e[S].mean(),e[aud].mean(),e[~S2].mean()])
    rs=np.array(rs); m=rs.mean(0); k=f'{",".join(map(str,fixed))}+audit vs {",".join(map(str,base))}'
    res['audit'][k]=dict(blind_audit=float(m[0]),blind_fixed=float(m[1]),change_pct=float(100*(m[0]/m[1]-1)),share_better=float((rs[:,0]<rs[:,1]).mean()),
      est_fixed=float(m[2]),est_audit=float(m[3]),est_audit_sd=float(rs[:,3].std()),true=float(m[4]),est_fixed_abs_err=float(np.abs(rs[:,2]-rs[:,4]).mean()),est_audit_abs_err=float(np.abs(rs[:,3]-rs[:,4]).mean()))
    print(k,res['audit'][k],flush=True)
json.dump(res,open(out,'w'),indent=1)

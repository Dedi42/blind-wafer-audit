"""Random audit slot vs balanced audit schedule (blind slots cycled across lots in a random order, random start). Public data, lot-out folds.
Scores: blind error, and error of the blind-error estimate from audit wafers.  usage: <bosch dir> <out json>"""
import sys,json; bdir,out=sys.argv[1],sys.argv[2]; sys.argv=[sys.argv[0],bdir]
src=open(__file__.replace('audit_balanced_bosch','blind_audit_bosch'),encoding='utf-8').read(); exec(src[:src.index('for lab,plan')])
def run(S):
    P=np.full(N,np.nan)
    for l in L: P[lot==l]=ridge(np.where((lot!=l)&S)[0],np.where(lot==l)[0])
    return P
res={}
for fixed in ((1,),(1,10),(1,5,10)):
    S=np.isin(pos,fixed); blind=[p for p in range(1,11) if p not in fixed]; out_={}
    for mode in ('random','balanced'):
        rs=[]
        for _ in range(300):
            aud=np.zeros(N,bool); cyc=list(R.permutation(blind)); st=R.integers(len(cyc))
            for i,l in enumerate(R.permutation(L)):
                ix=np.where((lot==l)&~S)[0]
                if mode=='random': aud[R.choice(ix)]=True
                else:
                    want=[cyc[(st+i+j)%len(cyc)] for j in range(len(cyc))]; pick=next(p for p in want if ((lot==l)&(pos==p)).any()); aud[np.where((lot==l)&(pos==pick))[0][0]]=True
            P=run(S); e=np.abs(P-y)          # estimate scored before the audit wafers enter training
            S2=S|aud; e2=np.abs(run(S2)-y)
            rs.append([e[aud].mean(),e[~S].mean(),e2[~S2].mean(),len(np.unique(pos[aud]))])
        rs=np.array(rs); out_[mode]=dict(est_mean=float(rs[:,0].mean()),true=float(rs[:,1].mean()),est_abs_err=float(np.abs(rs[:,0]-rs[:,1]).mean()),est_sd=float((rs[:,0]-rs[:,1]).std()),blind_after=float(rs[:,2].mean()),positions_covered=float(rs[:,3].mean()))
    res[','.join(map(str,fixed))]=out_; print(fixed,{m:{k:round(v,3) for k,v in d.items()} for m,d in out_.items()},flush=True)
json.dump(res,open(out,'w'),indent=1)

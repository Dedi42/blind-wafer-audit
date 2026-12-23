"""Reviewer round-1 analyses on public data. (A) equal-cost replacement audit vs fixed and rotating plans;
(B) slot-averaged estimand vs wafer-averaged; (C) IPW active testing (wafer drawn with prob ~ distance, weighted);
(D) conditional shift: does position explain held-out residuals given x? IW effective sample size.
(E) false alarms of the lot-by-lot rule for a mid-lot plan.  usage: <bosch dir> <out json>"""
import sys,os,json; bdir,out=sys.argv[1:3]; sys.argv=[sys.argv[0],bdir]
cd=os.path.dirname(os.path.abspath(__file__))+'/'; src=open(cd+'blind_audit_bosch.py',encoding='utf-8').read(); exec(src[:src.index('for lab,plan')])
cm=open(cd+'compare_methods_bosch.py',encoding='utf-8').read(); exec(cm[cm.index('def fold'):cm.index('res={}')])
res={}; DR=200
def audit_pick(S,mode,Dd):
    aud=np.zeros(N,bool); wq=np.ones(N); blind=sorted(set(pos[~S])); cyc=list(R.permutation(blind)); st=R.integers(len(cyc))
    for i,l in enumerate(R.permutation(L)):
        ix=np.where((lot==l)&~S)[0]
        if not len(ix): continue
        if mode=='bal':
            pick=next(p for p in [cyc[(st+i+j)%len(cyc)] for j in range(len(cyc))] if ((lot==l)&(pos==p)&~S).any()); k=np.where((lot==l)&(pos==pick))[0][0]
        elif mode=='rand': k=R.choice(ix)
        else:  # IPW active testing: prob ~ distance
            q=Dd[ix]/Dd[ix].sum(); j=R.choice(len(ix),p=q); k=ix[j]; wq[k]=1/(len(ix)*q[j])
        aud[k]=True
    return aud,wq
# (A) replacement at equal cost
A={}
for base,keep in (((1,10),(10,)),((1,5,10),(5,10)),((1,),())):
    Sb=np.isin(pos,base); eb=np.abs(fold(Sb)[0]-y)[~Sb].mean()
    Sk=np.isin(pos,keep); r=[];
    for d in range(DR):
        aud,_=audit_pick(Sk,'bal',None); S2=Sk|aud; r.append(np.abs(fold(S2)[0]-y)[~S2].mean())
    # rotating plan with same count per lot
    ro=[]
    for d in range(DR):
        S2=np.zeros(N,bool)
        for l in L:
            ix=np.where(lot==l)[0]; S2[R.choice(ix,min(len(base),len(ix)),replace=False)]=True
        ro.append(np.abs(fold(S2)[0]-y)[~S2].mean())
    A[','.join(map(str,base))]=dict(fixed=float(eb),replace_audit=float(np.mean(r)),replace_audit_lower_share=float(np.mean(np.array(r)<eb)),rotating=float(np.mean(ro)))
    print('A',base,A[','.join(map(str,base))],flush=True)
res['replacement']=A
# (B)(C) estimands and IPW active testing, frozen model of the fixed plan
B={}
for plan in ((1,),(1,10),(1,5,10),(3,6,8)):
    S=np.isin(pos,plan); P,Dd=fold(S); e=np.abs(P-y); o=~S
    wafer_mean=e[o].mean(); slot_mean=np.mean([e[o&(pos==p)].mean() for p in sorted(set(pos[o]))])
    bal=[];ipw=[];rnd=[]
    for d in range(DR):
        a,_=audit_pick(S,'bal',Dd); bal.append(e[a].mean())
        a,_=audit_pick(S,'rand',Dd); rnd.append(e[a].mean())
        a,wq=audit_pick(S,'ipw',Dd); ipw.append((e[a]*wq[a]).mean())
    f=lambda v,t:dict(mean=float(np.mean(v)),bias_pct=float(100*(np.mean(v)/t-1)),abs_err=float(np.mean(np.abs(np.array(v)-t))))
    B[','.join(map(str,plan))]=dict(wafer_mean=float(wafer_mean),slot_mean=float(slot_mean),balanced=f(bal,wafer_mean),balanced_vs_slotmean=f(bal,slot_mean),random=f(rnd,wafer_mean),ipw_active=f(ipw,wafer_mean))
    print('B',plan,B[','.join(map(str,plan))],flush=True)
res['estimands']=B
# (D) conditional shift: all wafers measured, lot-out; does position improve held-out prediction given x?
Pa,_=fold(np.ones(N,bool)); ra=y-Pa
Xp=X; X=np.c_[Xp,pos]; Pb,_=fold(np.ones(N,bool)); X=Xp
ea,eb2=np.abs(Pa-y),np.abs(Pb-y)
lw=np.array([ea[lot==l].mean()-eb2[lot==l].mean() for l in L])
from scipy.stats import spearmanr
res['conditional']=dict(mae_x=float(ea.mean()),mae_x_pos=float(eb2.mean()),lots_better=int((lw>0).sum()),resid_pos_spearman=[float(v) for v in spearmanr(pos,ra)],
   resid_slot1_minus_rest=float(ra[pos==1].mean()-ra[pos!=1].mean()))
print('D',res['conditional'],flush=True)
S=np.isin(pos,(1,)); ess=[]
for l in L:
    tr=np.where(lot!=l)[0]; trS=tr[S[tr]]; w_=wts(clf(tr,(~S[tr]).astype(int),trS),(~S[tr]).mean()); ess.append(w_.sum()**2/(w_**2).sum()/len(w_))
res['iw_ess_share_plan1']=float(np.mean(ess)); print('ESS share',np.mean(ess))
json.dump(res,open(out,'w'),indent=1)

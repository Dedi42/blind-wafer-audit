"""Extra BOSCH tests: (A) boosting model, (B) wafer position as an input, (C) every fixed plan of 1-3 positions: does the Step-2 AUC flag the hidden gap?
usage: <bosch dir> <out json>"""
import sys,json,itertools; bdir,out=sys.argv[1],sys.argv[2]; sys.argv=[sys.argv[0],bdir]
src=open(__file__.replace('blind_bosch_more','blind_audit_bosch'),encoding='utf-8').read(); exec(src[:src.index('for lab,plan')])
from sklearn.ensemble import HistGradientBoostingRegressor as GB; from scipy.stats import spearmanr
X0=X.copy()
def fitp(tr,te,how):
    if how=='boost': return GB(max_iter=200,learning_rate=.05,max_leaf_nodes=7,min_samples_leaf=3,random_state=0).fit(X0[tr],y[tr]).predict(X0[te])
    Z=np.c_[X0,pos,np.log(pos)] if how=='ridge+pos' else X0; s=StandardScaler().fit(Z[tr])
    return RidgeCV(np.logspace(0,5,16)).fit(np.clip(s.transform(Z[tr]),-4,4),y[tr]).predict(np.clip(s.transform(Z[te]),-4,4))
def run(S,how='ridge'):
    P=np.full(N,np.nan)
    for l in L: P[lot==l]=fitp(np.where((lot!=l)&S)[0],np.where(lot==l)[0],how)
    return P
res={'models':{}}
for how in ('boost','ridge+pos'):
    for lab,plan in [('1',(1,)),('1,10',(1,10)),('1,5,10',(1,5,10)),('2,5,9',(2,5,9)),('3,6,8',(3,6,8))]:
        if how=='ridge+pos' and len(plan)==1: continue
        S=np.isin(pos,plan); o=~S; e=np.abs(run(S,how)-y); G=[]
        for _ in range(50):
            T=np.zeros(N,bool)
            for l in L: ix=np.where(lot==l)[0]; T[R.choice(ix,S[ix].sum(),replace=False)]=True
            G.append(np.abs(run(T,how)-y)[o].mean())
        r=dict(reported=float(e[S].mean()),blind=float(e[o].mean()),rotating=float(np.mean(G)),rot_better_share=float(np.mean(np.array(G)<e[o].mean())))
        res['models'][how+' '+lab]=r; print(how,lab,{k:round(v,3) for k,v in r.items()},flush=True)
# (C) all fixed plans of 1-3 positions
rows=[]
for k in (1,2,3):
    for plan in itertools.combinations(range(1,11),k):
        S=np.isin(pos,plan); o=~S; e=np.abs(run(S)-y); pb=np.full(N,np.nan)
        for l in L:
            tr=np.where(lot!=l)[0]; te=np.where(lot==l)[0]; pb[te]=clf(tr,(~S[tr]).astype(int),te)
        rows.append(dict(plan=list(plan),k=k,auc=float(roc_auc_score(o,pb)),reported=float(e[S].mean()),blind=float(e[o].mean()),first=1 in plan,last=10 in plan))
    print('done k',k,flush=True)
A=np.array([r['auc'] for r in rows]); Q=np.array([r['blind']/r['reported'] for r in rows]); rho=spearmanr(A,Q)
res['all_plans']=rows; res['spearman']=[float(rho.correlation),float(rho.pvalue)]
for th in (.8,.9):
    f=A>=th; res[f'flag_{th}']=dict(n_flag=int(f.sum()),n=len(A),ratio_flag=float(np.median(Q[f])) if f.any() else None,ratio_rest=float(np.median(Q[~f])),max_ratio_rest=float(Q[~f].max()))
print('spearman',res['spearman'],{k:v for k,v in res.items() if k.startswith('flag')})
json.dump(res,open(out,'w'),indent=1)

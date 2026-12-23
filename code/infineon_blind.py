"""Public Infineon data: every wafer of 54 lots tested. Plans fixed in advance: routine slots of the paper (1,12,25; 1,14,24; subsets) plus
mid-only. Folds by lot (10). Lot-averaged reported and blind error, lot bootstrap, rotating plan of the same size, known-truth audit (300 draws).
usage: <pkl> <raw|log> <out json>"""
import json,sys
import numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import RidgeCV; from sklearn.preprocessing import StandardScaler; from sklearn.ensemble import HistGradientBoostingRegressor as GB
def fitpred(kind,Xa,ya,Xb):
    if kind=='ridge':
        s=StandardScaler().fit(Xa); return RidgeCV(np.logspace(0,5,12)).fit(np.clip(s.transform(Xa),-5,5),ya).predict(np.clip(s.transform(Xb),-5,5))
    return GB(max_iter=150,learning_rate=.06,max_leaf_nodes=15,random_state=0).fit(Xa,ya).predict(Xb)
pk,sc,out=sys.argv[1:4]; D=pd.read_pickle(pk); D=D[~D.index.duplicated()]; D=D[[c for c in D if D[c].notna().mean()>.6]]
y=D.y.values.astype(float); y=np.log(y) if sc=='log' else y; X=D.drop(columns=['y','class']); X=X.fillna(X.median()).values.astype(float); l,u=np.quantile(X,[.005,.995],axis=0); X=np.clip(X,l,u); X=X[:,X.std(0)>1e-9]
lot=pd.factorize(D.index.get_level_values(0))[0]; w=D.index.get_level_values(1).values.astype(int); y=(y-y.mean())/y.std(); R=np.random.default_rng(0); L=lot.max()+1; K=R.permutation(L)[lot]%10
res=dict(n=len(y),lots=int(L),features=X.shape[1],scale=sc); print(res)
def cv(kind,p):
    P=np.empty(len(y))
    for k in range(10): a=np.where((K!=k)&p)[0]; b=np.where(K==k)[0]; P[b]=fitpred(kind,X[a],y[a],X[b])
    return P
def per(e,m): return np.array([e[(lot==i)&m].mean() if ((lot==i)&m).any() else np.nan for i in range(L)])
for kind in('ridge','boosting'):
    P=cv(kind,np.ones(len(y),bool)); print(kind,'all-slot E %.3f R2 %.2f mean-model E %.3f'%(np.abs(P-y).mean(),1-((P-y)**2).sum()/((y-y.mean())**2).sum(),np.abs(y-y.mean()).mean()))
    for pl in([1],[13],[25],[1,25],[12,25],[14,24],[1,12,25],[1,14,24],[6,13,20]):
        p=np.isin(w,pl); e=np.abs(cv(kind,p)-y); r,b=per(e,p),per(e,~p); ok=np.isfinite(r)&np.isfinite(b); r,b=r[ok],b[ok]; n=len(r)
        i=R.integers(0,n,(4000,n)); ci=np.quantile(b[i].mean(1)/r[i].mean(1),[.025,.975])
        rot=np.zeros(len(y),bool)
        for j in range(L): q=np.where(lot==j)[0]; rot[R.choice(q,min(len(pl),len(q)),False)]=True
        er=np.abs(cv(kind,rot)-y); ro=np.nanmean(per(er,~rot))
        G=[e[(lot==j)&~p] for j in np.where(ok)[0]]; est=np.array([[R.choice(g) for g in G] for _ in range(300)]).mean(1)
        res[f'{kind} {pl}']=dict(lots=n,rep=float(r.mean()),blind=float(b.mean()),ratio=float(b.mean()/r.mean()),ci=ci.tolist(),rot=float(ro),audit_bias_pct=float(100*(est.mean()/b.mean()-1)),audit_sd_pct=float(100*est.std()/b.mean()))
        v=res[f'{kind} {pl}']; print(kind,pl,'rep %.3f blind %.3f ratio %.2f [%.2f %.2f] rot %.3f audit bias %.1f%% sd %.1f%%'%(v['rep'],v['blind'],v['ratio'],*ci,ro,v['audit_bias_pct'],v['audit_sd_pct']),flush=True)
json.dump(res,open(out,'w'),indent=1)

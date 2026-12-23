"""Can any model predict the Infineon test value in lots it has not seen? Grouped 10-fold. usage: <pkl> <out json>"""
import sys,json; from sklearn.ensemble import ExtraTreesRegressor as ET,RandomForestRegressor as RF; from sklearn.metrics import roc_auc_score as auc; from scipy.stats import spearmanr
import numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import RidgeCV; from sklearn.preprocessing import StandardScaler; from sklearn.ensemble import HistGradientBoostingRegressor as GB
def fitpred(kind,Xa,ya,Xb):
    if kind=='ridge':
        s=StandardScaler().fit(Xa); return RidgeCV(np.logspace(0,5,12)).fit(np.clip(s.transform(Xa),-5,5),ya).predict(np.clip(s.transform(Xb),-5,5))
    return GB(max_iter=150,learning_rate=.06,max_leaf_nodes=15,random_state=0).fit(Xa,ya).predict(Xb)
D=pd.read_pickle(sys.argv[1]); y=np.log(D.y.values); yb=(D['class']=='bad').values; lot=pd.factorize(D.index.get_level_values(0))[0]; w=D.index.get_level_values(1).values; res={}
for nm,q in(('tool2',lambda c:int(c.split('_')[1])>24),('both',lambda c:True)):
    X=D[[c for c in D if c.startswith('sensor') and q(c)]]; k=X.notna().all(axis=1).values if nm=='both' else np.ones(len(D),bool); X=X.fillna(X.median()).values[k]; X=np.clip(X,*np.quantile(X,[.005,.995],axis=0)); X=X[:,X.std(0)>1e-9]; yy=y[k]; yy=(yy-yy.mean())/yy.std(); l=pd.factorize(lot[k])[0]; K=np.random.default_rng(0).permutation(l.max()+1)[l]%10
    for m in('ridge','boosting','ET','RF'):
        P=np.empty(len(yy))
        for f in range(10):
            a,b=K!=f,K==f; P[b]=fitpred(m,X[a],yy[a],X[b]) if m in('ridge','boosting') else (ET if m=='ET' else RF)(300,min_samples_leaf=3,max_features=.3,n_jobs=6,random_state=0).fit(X[a],yy[a]).predict(X[b])
        wl=lambda v:v-pd.Series(v).groupby(l).transform('mean').values
        res[nm+' '+m]=dict(n=int(k.sum()),lots=int(l.max()+1),R2=float(1-((P-yy)**2).sum()/(yy**2).sum()),rho=float(spearmanr(P,yy)[0]),rho_within=float(spearmanr(wl(P),wl(yy))[0]),auc_bad=float(auc(yb[k],P))); print(nm,m,{a:round(b,2) for a,b in res[nm+' '+m].items()},flush=True)
json.dump(res,open(sys.argv[2],'w'),indent=1)

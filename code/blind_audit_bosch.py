"""Blind-slot audit on public BOSCH data (every wafer measured, so the truth is known).
For a fixed metrology plan: (1) support check: can sensors tell blind wafers from measured ones (AUC)?
(2) estimate the error on blind wafers WITHOUT their metrology: importance-weighted (IW) error of measured wafers,
weights from a sensor classifier blind-vs-measured; compare with the naive (reported) error and the true blind error.
(3) correction: IW-weighted training.  Lot-out folds.  usage: <bosch dir>"""
import sys,re,warnings; warnings.filterwarnings('ignore'); import numpy as np,pandas as pd,h5py
from sklearn.linear_model import RidgeCV,LogisticRegressionCV; from sklearn.preprocessing import StandardScaler; from sklearn.metrics import roc_auc_score
b=sys.argv[1]; R=np.random.default_rng(0)
d=pd.read_csv(b+'/Si_Oxide_etch_89_points.csv'); w=d.groupby('experiment_key').agg(y=('si_etch','mean'),lot=('lot_number','first'),pos=('wafer_number','first'))
D=h5py.File(b+'/Dictionary_process.nc','r')['data'][:]; F=h5py.File(b+'/Process_data.nc','r'); X={}; nm=lambda g:[x.decode() if isinstance(x,bytes) else str(x) for x in g['feature'][:]]; com=sorted(set.intersection(*[set(nm(F[k])) for k in F]))
for k in F:
    m=re.match(r'Day_(\d+)_(\d+)_(\d+)_Wafer_(\d+)',k)
    if not m: continue
    key='-'.join(m.groups()[:3])+'_'+m.group(4); g=F[k]; a=np.asarray(D[g['data'][:]],float); f=nm(g); a=a[:,[f.index(c) for c in com]]
    a=a[len(a)//10:-len(a)//10]; X[key]=np.r_[np.nanmean(a,0),np.nanstd(a,0)]
X=pd.DataFrame(X).T; k=w.index.intersection(X.index); w=w.loc[k]; X=X.loc[k].fillna(0); X=X.loc[:,X.std()>1e-9].values
y,lot,pos=w.y.values,w.lot.values,w.pos.values; N=len(y); L=np.unique(lot)
def ridge(tr,te,sw=None):
    s=StandardScaler().fit(X[tr]); return RidgeCV(np.logspace(0,5,16)).fit(np.clip(s.transform(X[tr]),-4,4),y[tr],sample_weight=sw).predict(np.clip(s.transform(X[te]),-4,4))
def clf(tr,lab,te):
    s=StandardScaler().fit(X[tr]); c=LogisticRegressionCV(Cs=np.logspace(-3,1,9),cv=3,max_iter=3000).fit(np.clip(s.transform(X[tr]),-4,4),lab)
    return c.predict_proba(np.clip(s.transform(X[te]),-4,4))[:,1]
def wts(p,prior): r=p/(1-p+1e-9)*(1-prior)/prior; return np.clip(r,0,np.quantile(r,.95)*1+1e-9)
for lab,plan in [('1 only',(1,)),('1,10',(1,10)),('1,5,10',(1,5,10)),('2,5,9',(2,5,9)),('3,6,8',(3,6,8))]:
    S=np.isin(pos,plan); P=np.full(N,np.nan); Pw=np.full(N,np.nan); Wm=np.full(N,np.nan); pb=np.full(N,np.nan)
    for l in L:
        tr=np.where(lot!=l)[0]; te=np.where(lot==l)[0]; trS=tr[S[tr]]
        P[te]=ridge(trS,te)
        # classifier blind vs measured, trained on training lots (sensors of blind wafers exist, metrology does not)
        pb[te]=clf(tr,(~S[tr]).astype(int),te); prior=(~S[tr]).mean()
        ptr=clf(tr,(~S[tr]).astype(int),trS); Pw[te]=ridge(trS,te,wts(ptr,prior))
        Wm[te]=wts(pb[te],prior)
    e=np.abs(P-y); ew=np.abs(Pw-y); o=~S
    auc=roc_auc_score(o,pb); naive=e[S].mean(); true=e[o].mean()
    iw=(Wm[S]*e[S]).sum()/Wm[S].sum(); ess=Wm[S].sum()**2/(Wm[S]**2).sum()
    lw=np.array([ew[(lot==l)&o].mean()-e[(lot==l)&o].mean() for l in L])
    print(f'plan {lab:7s} AUC blind-vs-measured {auc:.2f} | blind error: true {true:.3f}, naive estimate {naive:.3f} ({100*(naive/true-1):+.0f}%), IW estimate {iw:.3f} ({100*(iw/true-1):+.0f}%), ESS {ess:.0f}/{S.sum()} | IW training blind error {ew[o].mean():.3f} ({100*(ew[o].mean()/true-1):+.0f}%, better in {(lw<0).sum()}/10 lots)',flush=True)

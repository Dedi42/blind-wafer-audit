"""Does a richer sensor set (process + OES) remove the blind-wafer gap or the estimator bias? Same comparison as
compare_methods_bosch.py, with 128 OES band features added. usage: <bosch dir> <oes csv> <out json>"""
import sys,json; bdir,oes,out=sys.argv[1:4]; sys.argv=[sys.argv[0],bdir]
import os; cd=os.path.dirname(os.path.abspath(__file__))+'/'
src=open(cd+'blind_audit_bosch.py',encoding='utf-8').read(); exec(src[:src.index('for lab,plan')])
O=pd.read_csv(oes,index_col=0); O.index=O.index.astype(str); keep=w.index.isin(O.index); print('wafers with OES',keep.sum(),'of',len(w))
X=np.c_[X[keep],np.log1p(O.loc[w.index[keep]].values)]; w=w[keep]; y,lot,pos=w.y.values,w.lot.values,w.pos.values; N=len(y); L=np.unique(lot)
X=X[:,X.std(0)>1e-9]; print('features',X.shape)
cm=open(cd+'compare_methods_bosch.py',encoding='utf-8').read(); body=cm[cm.index('def fold'):].replace("range(1 if mode.startswith('Unc') else 200)","range(1 if mode.startswith('Unc') else 100)")
exec(body)

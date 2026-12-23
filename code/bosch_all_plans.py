"""Which three-position plans hide least? All 120 plans, ridge, lot-out. usage: <bosch dir> <out json>"""
import sys,json; bdir,out=sys.argv[1:3]; sys.argv=['x',bdir]; from itertools import combinations
import os; C=os.path.dirname(os.path.abspath(__file__))+'/'; src=open(C+'blind_audit_bosch.py',encoding='utf-8').read(); exec(src[:src.index('for lab,plan')]); cm=open(C+'compare_methods_bosch.py',encoding='utf-8').read(); exec(cm[cm.index('def fold'):cm.index('res={}')])
rows=[]
for p in combinations(range(1,11),3):
    S=np.isin(pos,p); e=np.abs(fold(S)[0]-y); o=~S; rows.append(dict(plan=p,rep=float(e[S].mean()),blind=float(e[o].mean()),ratio=float(e[o].mean()/e[S].mean()),n=int(S.sum()),maxgap=int(max(min(abs(b-a) for a in p) for b in range(1,11)))))
rotR=np.random.default_rng(4); rot=[]
for _ in range(100):
    S=np.zeros(N,bool)
    for l in L: i=np.where(lot==l)[0]; S[rotR.choice(i,min(3,len(i)),replace=False)]=True
    e=np.abs(fold(S)[0]-y); rot.append((e[S].mean(),e[~S].mean()))
D=pd.DataFrame(rows); D['cls']=D.plan.map(lambda p:'even spread: one in 1-3, 4-7, 8-10' if p[0]<=3 and 4<=p[1]<=7 and p[2]>=8 else ('middle only (3-8)' if p[0]>=3 and p[2]<=8 else ('one side' if p[2]<=5 or p[0]>=6 else 'other')))
G=D.groupby('cls').agg(n=('ratio','size'),blind=('blind','median'),blind_max=('blind','max'),ratio=('ratio','median'),ratio_max=('ratio','max')); print(G.round(2)); print(D.groupby('maxgap').agg(n=('ratio','size'),blind=('blind','median'),blind_max=('blind','max'),ratio=('ratio','median'),rmax=('ratio','max')).round(2)); print('share hiding >20%%: %.2f'%(D.ratio>1.2).mean()); print(D[D.plan.isin([(2,5,9),(3,6,8),(1,5,10)])]); r=np.array(rot); print('rotating rep/blind',r.mean(0)); print(D.sort_values('blind').head(8)); print('spearman blind vs maxgap',D[['blind','maxgap','ratio']].corr('spearman').round(2).values.tolist())
json.dump(dict(plans=rows,classes=G.reset_index().to_dict('records'),rotating=r.mean(0).tolist(),share_hiding20=float((D.ratio>1.2).mean())),open(out,'w'),indent=1)

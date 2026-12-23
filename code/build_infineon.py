"""Per-wafer features of the public Infineon data; restores values that a German spreadsheet turned into dates (19.Mai = 19.5; Jän.91 = 1.91) and
adds means of four equal time blocks. usage: <dir> <out pkl>"""
import sys,re,numpy as np,pandas as pd
d,out=sys.argv[1:3]; M={m:i+1 for i,m in enumerate(['j?n','feb','m?r','apr','mai','jun','jul','aug','sep','okt','nov','dez'])}
def mon(s):
    s=s.lower(); s=s if s in M else s[0]+'?'+s[2:]; return M.get(s)
def dec(s):
    m=re.fullmatch(r'(\d{1,2})\.([^\d.]{3})',s)
    if m and mon(m[2]): return float(f'{int(m[1])}.{mon(m[2])}')
    m=re.fullmatch(r'([^\d.]{3})\.(\d{2})',s)
    if m and mon(m[1]): return float(f'{mon(m[1])}.{m[2]}')
    return np.nan
r=pd.read_csv(d+'/response.csv',sep=';').drop_duplicates(['lot','wafer']); r['y']=r.response.astype(float); r=r.set_index(['lot','wafer']); F=[]
for f in('1','2'):
    e=pd.read_csv(f'{d}/equipment{f}.csv',sep=';',encoding='latin1',low_memory=False); c=list(e.columns[3:]); v=pd.DataFrame(index=e.index); fail=n=0; ex=set()
    for k in c:
        a=pd.to_numeric(e[k],errors='coerce'); b=a.isna()&e[k].notna(); u={s:dec(s) for s in e[k][b].unique()}; ex|={s for s,x in u.items() if x!=x}; a[b]=e[k][b].map(u); n+=int(b.sum()); fail+=int((a.isna()&b).sum()); v[k]=a.astype('float32')
    print(f,'dates',n,'not restored',fail,sorted(ex)[:8]); q=e.groupby(['lot','wafer']).cumcount()//44; g=v.groupby([e.lot,e.wafer]); A=[g.mean().add_suffix('_m'),g.std(ddof=0).add_suffix('_s')]
    A+=[v[q==j].groupby([e.lot[q==j],e.wafer[q==j]]).mean().add_suffix(f'_q{j}') for j in range(4)]; F.append(pd.concat(A,axis=1))
D=r[['y','class']].join(F[0]).join(F[1]); print(D.shape); D.to_pickle(out)

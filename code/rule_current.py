"""The audit rule with every paired difference divided by the current routine error (mean routine error of the 50 lots before it).
Lots are resampled into runs of 600 lots, each preceded by 50 lots that only set the first scale; 1000 runs; slots drawn at random.
usage: rule_current.py bosch <bosch dir> <out json>   public data, plans' own gaps, not centred
       rule_current.py npz <file> <out json>          fully or densely measured lots (arrays e, lot, routine); net gaps g added after centring"""
import sys,os,json,numpy as np
mode,src_,out=sys.argv[1:4]; H=600; K=50; REP=1000; cd=os.environ.get('RELEASE_CODE') or os.path.dirname(os.path.abspath(__file__)); rd=lambda f:open(os.path.join(cd,f),encoding='utf-8').read()
ns=dict(np=np,ALPHA=.05); s=rd('rule_net3.py'); exec(s[s.index('def eb_cs'):s.index('GRID=')],ns); eb=ns['eb_cs']; R=np.random.default_rng(7)
def scaled(d,r): return d/(np.convolve(r,np.ones(K)/K,'valid')[:H])            # r has K+H lots, d has H
def decide(z,delta=.2,kmin=5,clip=.02):
    lo,hi=eb((np.clip(z,-2,3)+2)/5); lo=lo*5-2; hi=hi*5-2; ch=np.cumsum(z>3)/np.arange(1,len(z)+1); ok=np.arange(len(z))>=kmin-1
    F=lambda m:int(np.argmax(m&ok))+1 if (m&ok).any() else 10**6
    return F(lo>0),F(lo>delta),F((hi<delta)&(ch<=clip))
def summary(O):
    O=np.array(O); f=(O[:,1]<10**6)&(O[:,1]<O[:,2]); u=(O[:,2]<10**6)&(O[:,2]<O[:,1]); q=O[:,0]<10**6; md=lambda m,j:float(np.median(O[m,j])) if m.any() else None
    return dict(detected=float(q.mean()),fail=float(f.mean()),support=float(u.mean()),med_detected=md(q,0),med_fail=md(f,1),med_support=md(u,2),med_support_all=float(np.median(O[:,2])))
res={}
if mode=='bosch':
    sys.argv=['x',src_]; a=rd('blind_audit_bosch.py'); exec(a[:a.index('for lab,plan')]); c=rd('compare_methods_bosch.py'); exec(c[c.index('def fold'):c.index('res={}')])
    for plan in ((1,),(1,10),(1,5,10),(3,6,8)):
        S=np.isin(pos,plan); e=np.abs(fold(S)[0]-y); o=~S; fl=[l for l in L if (S&(lot==l)).any() and (o&(lot==l)).any()]; er={l:e[S&(lot==l)].mean() for l in fl}; ea={l:e[o&(lot==l)] for l in fl}; O=[]; G=np.random.default_rng(7)
        for _ in range(REP):
            ls=G.choice(fl,K+H); r=np.array([er[l] for l in ls]); O.append(decide(scaled(np.array([G.choice(ea[l])-er[l] for l in ls[K:]]),r)))
        v=summary(O); v['gap']=float(np.mean([ea[l].mean() for l in fl])/np.mean(list(er.values()))-1); res[','.join(map(str,plan))]=v; print(plan,v,flush=True)
else:
    F=np.load(src_,allow_pickle=True); e=F['e']; lv=F['lot']; rt=F['routine']; fl=[l for l in np.unique(lv) if (rt&(lv==l)).any() and (~rt&(lv==l)).any()]
    er={l:e[rt&(lv==l)].mean() for l in fl}; pool={l:e[~rt&(lv==l)]-er[l] for l in fl}; mu=np.concatenate(list(pool.values())).mean(); E=np.mean(list(er.values())); res['lots_pool']=len(fl)
    for g in (0,.1,.2,.3,.5):
        O=[]; G=np.random.default_rng(7)
        for _ in range(REP):
            ls=G.choice(fl,K+H); r=np.array([er[l] for l in ls]); d=np.array([G.choice(pool[l]) for l in ls[K:]])-mu+g*E; O.append(decide(scaled(d,r)))
        res[f'gap {g}']=v=summary(O); print(g,v,flush=True)
json.dump(res,open(out,'w'),indent=1)

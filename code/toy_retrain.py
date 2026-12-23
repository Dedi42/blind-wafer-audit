"""Toy: slot-memory VM (predicts a slot's mean from past measured wafers of that slot, else the global
plan mean). Blind slots carry an offset. Audit wafers enter training (retrain) or not (frozen).
Bias of the audit mean against the running estimand mean_l(e-bar_l). 4000 runs. usage: <out json>"""
import sys,json,numpy as np
R=np.random.default_rng(1); out={}
def sim(n,m,delta,sched,retrain,reps=4000,s=.3):
    b=[]; t=[]
    for _ in range(reps):
        off=R.normal(0,delta,m); seen=np.zeros(m); sm=np.zeros(m); perm=R.permutation(m); st=R.integers(m); e_a=E=0
        for l in range(n):
            y=off+R.normal(0,s,m); pred=np.where(seen>0,sm/np.maximum(seen,1),0) if retrain else np.zeros(m)
            e=np.abs(y-pred); a=perm[(st+l)%m] if sched=='balanced' else R.integers(m)
            e_a+=e[a]; E+=e.mean(); seen[a]+=1; sm[a]+=y[a]
        b.append(e_a/n); t.append(E/n)
    b,t=np.array(b),np.array(t); return dict(bias_pct=float(100*(b.mean()/t.mean()-1)),mc_se_pct=float(100*(b-t).std()/np.sqrt(reps)/t.mean()),rmse=float(np.sqrt(((b-t)**2).mean())))
for n in (22,66,154):
    for sched in ('balanced','random'):
        for rt in (True,False):
            k=f'lots {n} {sched} {"retrain" if rt else "frozen"}'; out[k]=sim(n,22,1.,sched,rt,reps=1500); print(k,out[k],flush=True)
json.dump(out,open(sys.argv[1],'w'),indent=1)

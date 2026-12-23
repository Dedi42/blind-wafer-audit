"""Three-outcome paired rule with a predictable-plug-in empirical-Bernstein confidence sequence
(Waudby-Smith & Ramdas, JRSSB 2024, Thm 2), valid with unknown variance for data bounded after clipping.
d is clipped to [-2E_rep, CB*E_rep] (CB env, default 3), and mapped to [0,1]. Production runs resample the dense F1 lots (300 and 600 lots).
Gaps are NET: differences are centred on zero, then g*E_rep is added (g = 0, .1, .2, .3, .5).
Support is withheld (kept open) if more than 2% of the differences so far were clipped from above.
"Within 300 lots" is read from the same 600-lot runs.
RULE=hedged uses the hedged betting capital process of WSR (Thm 3; theta=1/2, c=1/2, same predictable lambda),
evaluated on a grid of 401 means; the CS is the set of means whose capital stays below 1/alpha.
usage: <fab npz> <out json>"""
import sys,json,numpy as np
fnpz,out=sys.argv[1:3]; R=np.random.default_rng(7); ALPHA=.05; DELTA=.2; import os; CB=float(os.environ.get('CB','3')); CL=2.0
def eb_cs(x,alpha=ALPHA):
    # x in [0,1]; returns lower and upper bounds after each step (two-sided, alpha/2 each side via log(2/alpha))
    n=len(x); t=np.arange(1,n+1); mu_hat=(.5+np.cumsum(x))/(t+1); sig2=(.25+np.cumsum((x-mu_hat)**2))/(t+1)
    mu_prev=np.r_[.5,mu_hat[:-1]]; sig_prev=np.r_[.25,sig2[:-1]]
    lam=np.minimum(np.sqrt(2*np.log(2/alpha)/(sig_prev*t*np.log(1+t))),.5)
    v=4*(x-mu_prev)**2; psi=(-np.log(1-lam)-lam)/4
    S=np.cumsum(lam); c=np.cumsum(lam*x)/S; r=(np.log(2/alpha)+np.cumsum(v*psi))/S
    return c-r,c+r
GRID=np.linspace(0,1,401)
def hedged_cs(x,alpha=ALPHA,c=.5):
    n=len(x); t=np.arange(1,n+1); mu_hat=(.5+np.cumsum(x))/(t+1); sig2=(.25+np.cumsum((x-mu_hat)**2))/(t+1)
    sig_prev=np.r_[.25,sig2[:-1]]; lam=np.sqrt(2*np.log(2/alpha)/(sig_prev*t*np.log(1+t)))[:,None]; m=GRID[None,:]
    lp=np.minimum(lam,c/np.maximum(m,1e-9)); lm=np.minimum(lam,c/np.maximum(1-m,1e-9)); dx=x[:,None]-m
    Kp=np.cumsum(np.log1p(lp*dx),0); Km=np.cumsum(np.log1p(-lm*dx),0)
    K=np.logaddexp(Kp,Km)+np.log(.5); keep=K<np.log(1/alpha)
    keep=np.minimum.accumulate(keep,0)   # running intersection
    any_=keep.any(1); lo=np.where(any_,GRID[np.argmax(keep,1)],np.nan); hi=np.where(any_,GRID[len(GRID)-1-np.argmax(keep[:,::-1],1)],np.nan)
    return lo,hi
RULE=os.environ.get('RULE','eb')
def run(d,erep,kmin=5,clipmax=.02):
    L=CL*erep; U=CB*erep; x=(np.clip(d,-L,U)+L)/(L+U); lo,hi=(hedged_cs(x) if RULE=='hedged' else eb_cs(x)); lo=lo*(L+U)-L; hi=hi*(L+U)-L
    ch=np.cumsum(d>U)/np.arange(1,len(d)+1)
    for k in range(kmin-1,len(d)):
        tol=1e-9*erep   # strict comparisons: grid points of the hedged CS can coincide with 0 and delta*E_rep
        if lo[k]>DELTA*erep+tol: return 'fail',k+1
        if hi[k]<DELTA*erep-tol and ch[k]<=clipmax: return 'supported',k+1
    return 'open',len(d)
F=np.load(fnpz,allow_pickle=True); e=F['e']; lv=F['lot']; rt=F['routine']
fl=[l for l in np.unique(lv) if (rt&(lv==l)).any() and (~rt&(lv==l)).any()]
dpool={l:(e[~rt&(lv==l)]-e[rt&(lv==l)].mean()) for l in fl}; erep=e[rt].mean(); alld=np.concatenate([dpool[l] for l in fl])
res={'B_over_Erep':CB,'mean_d_over_Erep':float(alld.mean()/erep),'clipped_low':float(np.mean(alld<-CL*erep)),'clipped_high':float(np.mean(alld>CB*erep)),'n_lots_pool':len(fl)}
for H in (600,):
    for g in (0.0,.1,.2,.3,.5):
        oc=[];ks=[];ch=[]
        for _ in range(1000):
            ls=R.choice(fl,H); d=np.array([R.choice(dpool[l]) for l in ls])
            d=d-alld.mean()+g*erep; ch.append(np.mean(d>CB*erep))
            o,k=run(d,erep); oc.append(o); ks.append(k)
        r={o:float(np.mean([x==o for x in oc])) for o in ('fail','supported','open')}
        dec=[k for o,k in zip(oc,ks) if o!='open']; r['median_lots']=float(np.median(dec)) if dec else None
        fl_k=[k for o,k in zip(oc,ks) if o=='fail']; r['median_fail_lots']=float(np.median(fl_k)) if fl_k else None
        r['clipped_high']=float(np.mean(ch))
        for o in ('fail','supported'): r[o+'_by300']=float(np.mean([x==o and k<=300 for x,k in zip(oc,ks)]))
        res[f'{H} gap {g:.1f}']=r; print(H,g,r,flush=True)
json.dump(res,open(out,'w'),indent=1)

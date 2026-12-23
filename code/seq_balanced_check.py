"""Is the every-lot rule still valid with a balanced schedule and a frozen model? True gap set exactly at the margin (0.2 E_rep) or at 0;
22 blind slots with slot effects of SD tau*E_rep; false fail = L>0.2E_rep, false support = U<0.2E_rep at the margin. usage: <out json>"""
import sys,json,numpy as np; src=open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'rule_net3.py'),encoding='utf-8').read(); ALPHA=.05; exec(src[src.index('def eb_cs'):src.index('GRID=')])
R=np.random.default_rng(8); H=1500; m=22; res={}
for tau in (0,.3,.8):
    for sched in('random','balanced'):
        ff=fs=0; n=1000
        for _ in range(n):
            mu=R.normal(0,tau,m); mu+=.2-mu.mean(); pm=R.permutation(m); a=pm[(np.arange(H)+R.integers(m))%m] if sched=='balanced' else R.integers(0,m,H)
            d=np.clip(mu[a]+(R.gamma(1.5,1/1.5,H)-1)*.7,-2,3); lo,hi=eb_cs((d+2)/5); lo,hi=lo*5-2,hi*5-2; ff+=(lo[4:]>.2).any(); fs+=(hi[4:]<.2).any()
        res[f'tau {tau} {sched}']=dict(false_fail=ff/n,false_support=fs/n); print(tau,sched,ff/n,fs/n,flush=True)
json.dump(res,open(sys.argv[1],'w'),indent=1)

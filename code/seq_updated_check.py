"""False decisions at the margin when the model keeps changing and the scale is the mean routine error of the last 50 lots. Synthetic gamma errors, 22 blind slots, random slot; for a frozen model (constant, ageing) also a balanced schedule.
The routine error is constant, doubles linearly over 600 lots (ageing), or is a saw tooth +-30% every 50 lots (updates). True gap = .2 of the current routine error in every lot; slot effects SD tau. 1000 runs of 600 lots. usage: <out json>"""
import sys,os,json,numpy as np
ns=dict(np=np,ALPHA=.05); src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'rule_net3.py'),encoding='utf8').read(); exec(src[src.index('def eb_cs'):src.index('GRID=')],ns); eb=ns['eb_cs']; R=np.random.default_rng(8); H=600; K=50; m=22; res={}
T=np.arange(-K,H); P={'constant':np.ones(H+K),'ageing x2':1+np.clip(T,0,None)/H,'updates +-30%':1+.3*(2*((T%50)/49)-1)}
for nm,M,sch in [(n,M,'random') for n,M in P.items()]+[(n,P[n],'balanced') for n in('constant','ageing x2')]:
    for tau in(0,.3,.8):
        ff=fs=0
        for _ in range(1000):
            b=R.normal(0,tau,m); b=np.maximum(1.2+b-b.mean(),.05); b*=1.2/b.mean(); rt=M*R.gamma(1.5,1/1.5,(2,H+K)).mean(0); c=np.convolve(rt,np.ones(K)/K,'valid')[:H]; z=(M[K:]*b[R.integers(0,m,H) if sch=='random' else R.permutation(m)[(R.integers(m)+np.arange(H))%m]]*R.gamma(1.5,1/1.5,H)-rt[K:])/c
            lo,hi=eb((np.clip(z,-2,3)+2)/5); lo,hi=lo*5-2,hi*5-2; ch=np.cumsum(z>3)/np.arange(1,H+1); ff+=(lo[4:]>.2).any(); fs+=((hi<.2)&(ch<=.02))[4:].any()
        res[f'{nm} {sch} tau {tau}']=dict(false_fail=ff/1000,false_support=fs/1000); print(nm,sch,tau,ff/1000,fs/1000,flush=True)
json.dump(res,open(sys.argv[1],'w'),indent=1)

"""Fixed slots + one rotating audit slot per lot, against an all-fixed plan of the same cost. BOSCH, lot-out folds.
Scores: error on wafers not measured in their lot; and whether the audit wafers give an honest estimate of that error.  usage: <bosch dir>"""
import sys; sys.argv=[sys.argv[0],sys.argv[1]]
src=open(__file__.replace('audit_slot_bosch','blind_audit_bosch'),encoding='utf-8').read(); exec(src[:src.index('for lab,plan')])
def run(S):
    P=np.full(N,np.nan)
    for l in L: P[lot==l]=ridge(np.where((lot!=l)&S)[0],np.where(lot==l)[0])
    return P
for fixed,base in [((1,),(1,5)),((1,10),(1,5,10)),((1,10),(1,4,10)),((1,5,10),(1,4,7,10))]:
    Sb=np.isin(pos,base); eb=np.abs(run(Sb)-y)
    rs=[]
    for r in range(100):
        S=np.isin(pos,fixed); aud=np.zeros(N,bool)
        for l in L:
            ix=np.where((lot==l)&~S)[0]; aud[R.choice(ix)]=True
        S2=S|aud; e=np.abs(run(S2)-y); o=~S2&~Sb   # wafers blind under both plans
        rs.append([e[o].mean(),eb[o].mean(),e[S].mean(),e[aud].mean(),e[~S2].mean()])
    rs=np.array(rs); m=rs.mean(0)
    print(f'fixed {fixed} + 1 audit  vs  fixed {base}: blind error {m[0]:.3f} vs {m[1]:.3f} ({100*(m[0]/m[1]-1):+.0f}%, audit plan better in {(rs[:,0]<rs[:,1]).mean()*100:.0f}% of draws) | estimate of blind error: from fixed slots {m[2]:.3f}, from audit wafers {m[3]:.3f} (sd {rs[:,3].std():.3f}), true {m[4]:.3f}',flush=True)

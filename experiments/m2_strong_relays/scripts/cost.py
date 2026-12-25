"""Stored numbers, multiplications per symbol for detection only, and measured time per frame (one core, this machine).  python cost.py"""
from train import *
import csv
def med(f,r=5):
    t=[]
    for _ in range(r): a=time.perf_counter(); f(); t.append(time.perf_counter()-a)
    return 1e3*float(np.median(t))
rows=[]
for L in (3,5,7):
    m=load2(L,0,10); Z,_,_=frames(L,0,10,TAG2['dev'],range(4)); z=Z[0]; J=1<<L; D=10+L; nm=len(m['w_V'])-D; W=sum(t.size for t in m['W']); on=next(q for q in MODES if q[0]>0); lp=-(z[P:,None]-rec_T(z,m)[1][P:])**2/(2*m['var'])
    for k,name,st,mul,t in (('L','linear DFE',D,D,med(lambda:run_V(z,m,key='L'))),('V','Volterra DFE',D+nm,D+3*nm,med(lambda:run_V(z,m))),('N','compact network',D*H+H,D*H+H,med(lambda:run_N(z,m))),('T','trellis, learned table',J//2,J//2,med(lambda:rec_T(z,m))),
        ('W','ViterbiNet, frozen',W,100+5000+50*J,med(lambda:run_W(Z,m,(0,0)))/4),('W','ViterbiNet, trained online',W,100+5000+50*J,med(lambda:run_W(Z,m,on),1)/4)):
        rows.append(dict(L=L,receiver=k,name=name,stored_numbers=st,multiplications_per_symbol=mul,trellis_states=J//2 if k in 'TW' else '',ms_per_frame=round(t,3)))
    for name,f in (('relay decoding, one pass (equalizer BCJR + decoder)',lambda:decode(eq_bcjr(lp,L)[:N])),('relay decoding, four passes',lambda:[decode(eq_bcjr(lp,L)[:N]) for _ in range(4)])): rows.append(dict(L=L,receiver='',name=name,stored_numbers='',multiplications_per_symbol='',trellis_states=J//2,ms_per_frame=round(med(f),3)))
with open(ROOT2/'results'/'cost.csv','w',newline='') as f: w=csv.DictWriter(f,rows[0]); w.writeheader(); w.writerows(rows)
for r in rows: print(*r.values(),sep=' | ')

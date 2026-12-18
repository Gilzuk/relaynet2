import os,time
from compact_factory import switch
from factory_link import pair,c,np,pd,modes,rx
switch()
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
rng=np.random.default_rng(5021)
import sys
hz=int(sys.argv[1])
rows=[]
for b in range(390,600):
 H,G,ds,npaths=pair(b,120,60,hz)
 g=np.random.default_rng([732414,b])
 x=g.choice([-1.,1.],20000)
 n1=(g.normal(size=20000)+1j*g.normal(size=20000))/np.sqrt(2)
 P=4096;F=38;info=np.random.default_rng([77010,b]).choice([-1.,1.],(F,200))
 pil=x[:P];fill=x[P+404*F:];t=c.source(info,pil,fill)
 p=np.r_[t[:P],np.zeros(len(t)-P)]
 y=c.forward(t,H,n1*10**(-14/20))
 for method in rng.permutation(['DFE','NN2soft']):
  k,w=modes[method]
  start=time.perf_counter_ns()
  r=rx(y,p,k,w,P,F)
  ready=c.source(r,pil,fill)
  dt=(time.perf_counter_ns()-start)/1e6
  if b>=400:rows.append([b,method,dt,(r!=info).sum(),(r==info).all(1).sum()])
d=pd.DataFrame(rows,columns=['trial','method','ms','errors','correct_frames'])
d.to_csv(f'quarter_{hz}.csv',index=False)
for m,h in d.groupby('method'):
 print(m,h.errors.sum(),h.ms.quantile([.5,.95,.99]).values)

 for acq in (0,2):
  limit=1000*0.423/(4*hz)
  ok=h.ms+acq<=limit
  print(hz,limit,acq,ok.sum(),h.correct_frames[ok].sum()/7600)

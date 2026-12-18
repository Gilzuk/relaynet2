"""Incremental CPU benchmark on a common input stream at receiver 1."""
import time,os,csv
import numpy as np
import service as sv
from compact_factory import switch
from factory_link import pair
from coded import source,forward
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
fns={358:sv.run}
switch();fns[46]=sv.run
jobs=[(d,m) for d in fns for m in ('DFE','NN2soft','learned')]
gen=np.random.default_rng(70214)
with open('field_timing.csv','w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['trial','dimension','method','ns_per_symbol'])
 for b in range(195,400):
  H=pair(b,120,60,5)[0]
  g=np.random.default_rng([732414,b])
  x=g.choice([-1.,1.],20000);n=(g.normal(size=20000)+1j*g.normal(size=20000))/np.sqrt(2)
  info=np.random.default_rng([77010,b]).choice([-1.,1.],(38,200))
  t=source(info,x[:4096],x[4096+404*38:]);p=np.r_[t[:4096],np.zeros(15904)]
  y=forward(t,H,n*10**(-.7))
  for i in gen.permutation(len(jobs)):
   d,m=jobs[i];sv.run=fns[d];k,a=sv.modes[m]
   t0=time.process_time_ns();r=sv.rx(y,p,k,a,4096,38);elapsed=time.process_time_ns()-t0
   if b>=200:w.writerow([b,d,m,elapsed/20000])

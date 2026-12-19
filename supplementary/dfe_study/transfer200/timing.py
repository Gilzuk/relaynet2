"""Warm single-process paired receiver timings in ns per received symbol."""
from service import *
import os,platform,subprocess,csv
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
clock=time.process_time_ns
rng=np.random.default_rng(5292)
with open('timing.csv','w') as f:
 writer=csv.writer(f,lineterminator='\n')
 writer.writerow(['block','method','rx_ns_symbol','decode_ns_symbol','two_rx_ns_symbol'])
 for b in range(-5,200):
  P=4096
  F,info,pil,fill,p,y,h,noise=data('Echo64',max(b,0),14,P)
  for m in rng.permutation(['DFE','NN2soft','learned','int8','int16']):
   k,w=modes[m]
   t=clock();r=rx(y,p,k,w,P,F);t1=clock()-t
   v=c.forward(c.source(r,pil,fill),h,noise)
   t=clock();d=rx(v,p,k,w,P,F);t2=clock()-t
   z=np.ascontiguousarray(rng.normal(size=(F,404)));o=np.empty_like(info)
   t=clock()
   for _ in range(8):
    if w is None:fec(F,z,o)
    else:par(F,z,w,o)
   dt=clock()-t
   if b>=0:writer.writerow([b,m,t1/len(y),dt/(8*F*404),(t1+t2)/(len(y)+len(v))])
print(platform.python_version(),np.__version__,subprocess.getoutput('g++ -dumpfullversion'),os.sched_getaffinity(0))

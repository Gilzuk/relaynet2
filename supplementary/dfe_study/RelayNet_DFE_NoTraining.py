"""No labeled training; nominal model-based DFE; same test blocks as composite experiment."""
import RelayNet_Composite_DFE as m
import numpy as np, csv
from pathlib import Path
rows=[]
for b in range(m.B):
 rng=np.random.default_rng(50000+b);x,s,y,_=m.data(rng,m.N,10);noise=rng.normal(0,np.sqrt(.05),m.N);fade=np.sqrt(rng.exponential(1.,m.N));sl=slice(205,-5)
 def add(name,u):
  u=u/np.sqrt(np.mean(u*u));out=np.where(u+noise/fade>=0,1.,-1.);rows.append(dict(block=b,method=name,errors=int(np.count_nonzero(out[sl]!=x[sl])),bits=len(x[sl])))
 add('Differential DF',np.where(m.diff(y)[:,5]>=0,1.,-1.))
 for L in [20,m.N]:
  ph=.5*np.angle(np.sum(y[:L]**2));c=m.coh(y,ph)
  for h1,h2,label in [(0.,0.,'No feedback'),(.5,.35,'Nominal DFE'),(.3,.2,'Nominal DFE low taps')]:
   h0=1/np.sqrt(1+h1*h1+h2*h2)
   w=np.zeros(13);w[5]=1/h0;w[11:]=[-h1,-h2]
   sh=m.decide(c,w,1.,1.,5,2);add(f'{label} ({L} samples)',sh*np.r_[1.,sh[:-1]])
with open(Path(__file__).with_name('RelayNet_DFE_NoTraining.csv'),'w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for name in dict.fromkeys(r['method'] for r in rows):
 v=np.array([r['errors']/r['bits'] for r in rows if r['method']==name]);print(name, v.mean(),2.0096*v.std(ddof=1)/np.sqrt(len(v)))

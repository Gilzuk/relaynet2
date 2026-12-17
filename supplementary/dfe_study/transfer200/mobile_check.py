from mobile import *
from scipy.special import j0
g=np.random.default_rng(5349)
for i,name in enumerate(profiles):
 delay,p=profiles[name];w=10**(np.array(p)/10);w/=w.sum()
 if i>=3:assert abs(np.sqrt(w@(np.array(delay)-w@delay)**2)-1)<.01
 for f in freq:
  x,H,N=draws(i,f,101);assert not np.array_equal(*H)
  y=channel(x,H[0],N[0])
  for t in [0,1,18,19,49,50,904,10000,19997,19999]:
   a=0j
   for k in range(32):
    if 0<=t+k-19<len(x):a+=np.interp(t,grid,H[0][:,k])*x[t+k-19]
   assert abs(y[t]-N[0][t]-amp(abs(a))*np.exp(1j*np.angle(a)))<1e-11
  # Independent list implementation of two-state survivor feedback.
  z=y[:150];T=tables[3]*np.exp(.5j*np.angle(np.sum(z[:20]**2)))
  paths=[(0,[0,0]),(0,[0,1])];bits=[]
  for t,v in enumerate(z):
   paths=[min([(q+abs(v-T[min(t,2),4*k+2*r[-1]+r[-2]])**2,r+[k]) for q,r in paths],key=lambda e:e[0]) for k in (0,1)]
   best=min(paths,key=lambda e:e[0])[1]
   if t>=5:bits.append(best[-6])
   if t>=7:
    j=4*bits[-1]+2*bits[-2]+bits[-3]
    T[2,j]+=.04*(z[t-5]-T[2,j]);T[2,7-j]=-T[2,j]
  np.testing.assert_array_equal(receiver(z,101,3),2*np.array(bits+best[-5:])-1)
  np.testing.assert_array_equal(receiver(z,101,2),detect(z,blind(z),track=True))
  d=receiver(z,101,4)
  np.testing.assert_array_equal(d[1:]*d[:-1],np.sign((z[1:]*z[:-1].conj()).real))
print('Passed 24 channel, full and reduced tracking and differential checks')
if '--time' in sys.argv:
 import pandas as pd
 from mobile_phase import post,rotate,phase_names
 rows=[]
 for b in range(110):
  x,H,N=draws(b%8,freq[b%3],b)
  y=channel(np.cumprod(x),H[0],N[0]*np.sqrt(.1))
  for k in g.permutation(8):
   start=time.perf_counter_ns()
   for _ in range(4):d=receiver(y,b,k) if k<5 else post(rotate(y),b,k-5)
   ns=(time.perf_counter_ns()-start)/4/len(x)
   if b>=10:rows.append([b,(methods+phase_names)[k],ns])
 t=pd.DataFrame(rows,columns=['block','receiver','ns'])
 t.to_csv('mobile_time.csv',index=False)
 print(t.groupby('receiver').ns.quantile([.25,.5,.75]))

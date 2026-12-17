from adapt import *
from itertools import product
# Compare the released decisions to exhaustive prefix search using the
# sequence of branch tables available when each observation arrived.
g=np.random.default_rng(91196)
for L in [3,5,7,9]:
 N=14
 bits=np.array(list(product([0,1],repeat=N)))
 codes=sum(np.pad(bits,((0,0),(r,0)))[:,:N]*2**(L-r-1) for r in range(L))
 for b in range(5):
  y=g.normal(size=N)+1j*g.normal(size=N)
  theta=.5*np.angle(np.sum(y**2))
  tab=tables[L]*np.exp(1j*theta)
  d=np.zeros(N);cost=np.zeros(len(bits))
  for t in range(N):
   cost+=abs(y[t]-tab[min(t,L-1),codes[:,t]])**2
   if t<5:continue
   best=bits[cost.argmin()]
   d[t-5]=2*best[t-5]-1
   if t>=L+4:
    j=sum(int(d[t-5-r]>0)*2**(L-1-r) for r in range(L))
    tab[-1,j]+=.04*(y[t-5]-tab[-1,j]);tab[-1,-1-j]=-tab[-1,j]
  d[-5:]=2*best[-5:]-1
  np.testing.assert_array_equal(d,rx(y,b,3,L))
for b in range(6):
 y=g.normal(size=500)+1j*g.normal(size=500)
 z=np.r_[y*np.exp(-.5j*np.angle(np.sum(y[:20]**2))),np.zeros(5)]
 for k in (1,2):
  W=weights[b,:156].reshape(13,12).copy()
  if k==2:W=np.vstack((W,np.zeros((11,12))))
  v=weights[b,156:].copy();d=np.ones(len(y))
  for i in range(5,len(y)):
   x=np.r_[z[i-5:i+6].real,d[i-1],d[i-2]]
   if k==2:x=np.r_[x,z[i-5:i+6].imag]
   h=np.tanh(x@W);q=h@v;d[i]=1 if q>=0 else -1
   J=np.outer(x,(1-h*h)*v) if k==2 else np.zeros_like(W)
   step=.04*(d[i]-q)/(.01+h@h+(J*J).sum())
   W+=step*J;v+=step*h
  np.testing.assert_array_equal(d,rx(y,b,k,3))
print('15 trellis and 12 neural decision checks passed')

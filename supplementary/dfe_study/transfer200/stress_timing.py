from stress import *
import pandas as pd
from itertools import product
# Validate complex lag-five recursion against exhaustive prefix likelihoods.
g=np.random.default_rng(4315)
for n in (8,10,12):
 a=np.array(list(product([-1.,1.],repeat=n)))
 for _ in range(12):
  h=g.normal(size=(n,3))+1j*g.normal(size=(n,3))
  y=g.normal(size=n)+1j*g.normal(size=n)
  q=pa(sum(h[:,i]*np.pad(a,((0,0),(i,0)))[:,:n] for i in range(3)),'ref')
  cost=np.cumsum(abs(q-y)**2,axis=1)
  np.testing.assert_array_equal(detect(y,table(h)),[a[cost[:,min(i+5,n-1)].argmin(),i] for i in range(n)])
rows=[]
for b in range(110):
 x,y,h,ph,c,pc,n=generate(10,b)
 p=np.exp(1j*ph)*amp(P@h)+np.sqrt(.05)*(g.normal(size=32)+1j*g.normal(size=32))
 funcs={'DFE':lambda:detect(y,w=weights[b]),'nominal':lambda:detect(y,blind(y)),
 'blindtrack':lambda:detect(y,blind(y),track=True),'raw34':lambda:detect(y,pilots(p)[0]),'shrink34':lambda:detect(y,pilots(p)[1]),'track34':lambda:detect(y,pilots(p)[0],track=True)}
 for name in g.permutation(list(funcs)):
  f=funcs[name];start=time.perf_counter_ns()
  for j in range(5):d=f()
  ns=(time.perf_counter_ns()-start)/5
  if b>=10:rows.append([b,name,ns/len(y),ns/1e6])
df=pd.DataFrame(rows,columns=['block','receiver','ns_per_symbol','ms_per_block'])
df.to_csv('stress_timing.csv',index=False)
print(df.groupby('receiver').ns_per_symbol.quantile([.25,.5,.75]))

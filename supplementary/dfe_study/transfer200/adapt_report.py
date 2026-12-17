from adapt import *
import pandas as pd
g=np.random.default_rng(91005)
W=g.multinomial(200,np.ones(200)/200,10000)/200
rows=[]
for n in [0,5,10,20]:
 r=np.load(f'adapt_{n}.npz')['counts'].astype(float)
 assert np.array_equal(r[...,3],r[...,0]+r[...,1]-2*r[...,2])
 for j,c in enumerate(labels):
  for k,name in enumerate(names):
   x=r[:,j,k,3]
   row=[n,c,name,int(x.sum()),x.mean()/19790]
   for i in [0,3]:
    d=(x-r[:,j,i,3])/19790
    row.extend([d.mean(),*np.quantile(W@d,[.025,.975])])
   rows.append(row)
df=pd.DataFrame(rows,columns='snr case receiver errors ber delta_frozen lower_frozen upper_frozen delta_track lower_track upper_track'.split())
df.to_csv('adapt_summary.csv',index=False)
print(df[(df.snr==10)&(df.receiver=='IQ')].round(6).to_string(index=False),flush=True)
if '--time' in sys.argv:
 rows=[]
 for b in range(60):
  x,y,h,ph,c,pc,n=generate(10,b)
  n1=y-np.exp(1j*ph)*amp(np.convolve(np.cumprod(x),h)[:len(y)])
  for L in [3,5,7,9]:
   z=link('ref' if L==3 else 'L'+str(L),b,0,h,ph,n1,10)(np.cumprod(x))
   for k in g.permutation(4):
    start=time.perf_counter_ns()
    for _ in range(3):d=rx(z,b,k,L)
    elapsed=(time.perf_counter_ns()-start)/3/len(z)
    if b>=10:rows.append([b,L,names[k],elapsed])
 t=pd.DataFrame(rows,columns=['block','L','receiver','ns'])
 t.to_csv('adapt_time.csv',index=False)
 print(t.groupby(['L','receiver']).ns.median().unstack())

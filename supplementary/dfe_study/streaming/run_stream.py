import ctypes as ct,os
from factory_link import pair,c,np,pd
from compact_factory import switch
import service as sv
switch()
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
fn=ct.CDLL('./stream.so').stream
fn.argtypes=[ct.c_int,c.C,c.D,c.D,c.D,np.ctypeslib.ndpointer(np.int32),c.D,c.D,c.D];fn.restype=None
perm=c.perm.astype(np.int32)
rng=np.random.default_rng(5021)
P=4096;F=38
d,q,tx=[np.empty(20000) for _ in range(3)]
times=np.empty(70);r=np.empty((38,200))
rows=[];frames=[]
for b in range(390,600):
 for hz in rng.permutation([5,20,70]):
  H=pair(b,120,60,hz)[0]
  g=np.random.default_rng([732414,b])
  x=g.choice([-1.,1.],20000)
  noise=(g.normal(size=20000)+1j*g.normal(size=20000))/np.sqrt(2)
  info=np.random.default_rng([77010,b]).choice([-1.,1.],(F,200))
  pil=x[:P];fill=x[P+404*F:];t=c.source(info,pil,fill)
  p=np.r_[t[:P],np.zeros(len(t)-P)]
  y=c.forward(t,H,noise*10**(-14/20))
  for k in rng.permutation([0,1]):
   fn(k,y,p,d,q,perm,r,tx,times)
   assert np.array_equal(tx[:19448],c.source(r,pil,fill)[:19448])
   if b<400:
    assert np.array_equal(r,sv.rx(y,p,k,None,P,F))
    continue
   m=['DFE','NN2'][k];limit=.423e9/(4*hz)
   misses=(p[:P]!=d[:P]).reshape(32,128).sum(1)
   hits=np.flatnonzero(np.convolve((misses<=1).astype(int),[1,1,1],'valid')==3)
   j=hits[0]+2 if len(hits) else None
   errors=(r!=info).sum(1)
   stamps=times[32:]
   assert np.all(stamps>=(P+404*np.arange(1,39)+12)*100)
   rows.append([b,hz,m,limit/1e6,(j+1)*128 if j is not None else None,times[j]/1e6 if j is not None else None,stamps[0]/1e6,stamps[-1]/1e6,errors.sum(),(stamps<=limit).sum(),((errors==0)&(stamps<=limit)).sum(),int(errors[0]==0 and stamps[0]<=limit)])
   frames.extend([b,hz,m,i+1,stamp/1e6,err] for i,(stamp,err) in enumerate(zip(stamps,errors)))
df=pd.DataFrame(rows,columns='trial hz method limit_ms lock_symbols lock_ms first_ms last_ms errors ready correct first_ok'.split())
df.to_csv('stream_results.csv',index=False)
pd.DataFrame(frames,columns='trial hz method frame ready_ms errors'.split()).to_csv('stream_frames.csv',index=False)
for key,h in df.groupby(['hz','method']):
 print(key,h.lock_ms.count(),h.lock_symbols.median(),h.lock_ms.median(),h.first_ms.median(),h.last_ms.median(),h.errors.sum(),h.ready.sum(),h.correct.sum(),h.first_ok.sum(),(h.last_ms<=h.limit_ms).sum())

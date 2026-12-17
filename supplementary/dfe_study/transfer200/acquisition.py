from urban import *
fn=ct.CDLL('./libacq.so').acquire;fn.argtypes=[I,I,I,C,D,D];fn.restype=None
keys=['Short DFE','Long linear','Long DFE','Long MLP4']
# Each post-prefix trial scores identical symbol positions across methods and prefix lengths.
edges=np.array([1,32,64,128,256,512,1024,2048,3072,4096,4352,4608,5120,6144,8192,12288,16384,19776])
def get(y,t,P,k):
 d=np.empty(len(y))
 fn(len(y),P,k,y,t,d)
 return d
def trial(job):
 name,f,b,P=job
 x,H,N=inputs(name,10,f,b)
 t=np.cumprod(x);n=10
 y=forward(t,H[0],N[0]*np.sqrt(.1))
 out=[]
 for k in range(4):
  d=get(y,t,P,k)
  r=d.copy();r[:P]=t[:P]
  v=forward(r,H[1],N[1]*np.sqrt(.1))
  e=get(v,t,P,k)
  def bits(a):return a[1:]*a[:-1]
  # Pre-update errors for each hop. Destination after transition is against original bits.
  a=bits(d)!=x[1:];q=bits(e)!=x[1:];h=bits(e)!=bits(r)
  z=np.stack([a,h,q],axis=1).astype(int)
  out.append(np.diff(np.r_[np.zeros((1,3),int),z.cumsum(0)][edges-1],axis=0))
 return np.array(out)
if __name__=='__main__':
 start=time.time()
 with s.Pool(6) as pool:
  for P,f in [(4096,70),(4096,300),(4096,5),(512,70),(2048,70)]:
   path=f'acq_{P}_{f}.npz'
   if Path(path).exists():continue
   names=['ETU','TDL-C','Echo64']
   z=np.array(pool.map(trial,[(name,f,b,P) for name in names for b in range(200)],chunksize=2),dtype=np.uint16).reshape(3,200,4,len(edges)-1,3)
   np.savez_compressed(path,counts=z,models=keys,edges=edges,names=names,pilots=P,fd=f,snr=10)
   print(P,f,time.time()-start,z[:,:,:,9:,-1].sum(3).mean(1)/15680,flush=True)

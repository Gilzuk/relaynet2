from stress import *
a=ct.CDLL('./libadapt.so')
for fn,ty in [(a.net,D),(a.track,C)]:
 fn.argtypes=[ct.c_int,C,ty,D,ct.c_int];fn.restype=None
labels=cases+['L5','L7','L9']
names=['frozen','output','IQ','tracking']
def basis(L):
 B=2*((np.arange(2**L)[:,None]>>np.arange(L-1,-1,-1))&1)-1
 h=np.r_[1,.5,.35,.25*.7**np.arange(L-3)]
 return np.ascontiguousarray(amp(np.tril(np.tile(h/np.linalg.norm(h),(L,1)))@B.T),complex)
tables={L:basis(L) for L in [3,5,7,9]}
def rx(y,b,k,L):
 ph=.5*np.angle(np.sum(y[:20]**2));d=np.empty(len(y))
 if k==3:a.track(len(y),y,tables[L]*np.exp(1j*ph),d,L)
 else:a.net(len(y),np.r_[y*np.exp(-1j*ph),np.zeros(5,complex)],weights[b],d,k)
 return d
def link(case,b,j,h,ph,noise,snr):
 if case in cases:return setup(case,b,j,h,ph,noise,snr)[0]
 g=np.random.default_rng(90100000+2*b+j)
 h=np.r_[h/h[0],.25*.7**np.arange(int(case[1])-3)*g.uniform(.6,1.4,int(case[1])-3)]
 h/=np.linalg.norm(h)
 return lambda t: np.exp(1j*ph)*amp(np.convolve(t,h)[:len(t)])+noise
def trial(job):
 snr,b=job
 x,y,h,ph,c,pc,n2=generate(snr,b)
 t=np.cumprod(x);n1=y-np.exp(1j*ph)*amp(np.convolve(t,h)[:len(t)])
 out=[]
 for case in labels:
  L=3 if case in cases else int(case[1])
  z=link(case,b,0,h,ph,n1,snr)(t);ch=link(case,b,1,c,pc,n2,snr)
  row=[]
  for k in range(4):
   r=rx(z,b,k,L)[5:];d=rx(ch(r),b,k,L)
   row.append(score(x,r,d))
  out.append(row)
 return out
if __name__=='__main__':
 with s.Pool(8) as pool:
  for n in [10,0,5,20]:
   r=np.array(pool.map(trial,[(n,b) for b in range(200)],chunksize=2),dtype=np.uint16)
   v=np.load(f'stress_{n}.npz')['counts']
   for k,j in [(0,0),(3,7)]:np.testing.assert_array_equal(r[:,:8,k],v[:,:,j])
   np.savez_compressed(f'adapt_{n}.npz',counts=r,names=names,cases=labels,bits=19790)
   print(n,r[:,:,:,3].mean(0)/19790,flush=True)

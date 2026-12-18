import coded as c
from coded import np,ct,I,D,C,s,time
lib=ct.CDLL('./impl2.so')
run=lib.run;run.argtypes=[I,I,C,D,D,D];run.restype=None
par=lib.parity;par.argtypes=[I,D,D,D];par.restype=None
fec=lib.fec;fec.argtypes=[I,D,D];fec.restype=None
W=np.load('codedgrid_slow.npz')['weights'];ones=np.ones(15)
def equal(y,p,k):
 d=np.empty(len(y));q=np.empty_like(d)
 run(len(y),k,y,p,d,q)
 return d,q
def rx(y,p,k,w,P,F):
 q=equal(y,p,k)[1];q[P-1]=p[P-1]
 z=(q[P:P+404*F]*q[P-1:P-1+404*F]).reshape(F,404)
 z=np.ascontiguousarray(z[:,c.inv]);o=np.empty((F,200))
 if w is None:fec(F,z,o)
 else:par(F,z,w,o)
 return o
def data(name,b,n,P):
 x,H,N=c.inputs(name,10,70,b)
 F=(19776-P)//404
 info=np.random.default_rng([77010,b]).choice([-1.,1.],(F,200))
 pil=x[:P];fill=x[P+404*F:]
 t=c.source(info,pil,fill);p=np.r_[t[:P],np.zeros(len(t)-P)]
 y=c.forward(t,H[0],N[0]*10**(-n/20))
 return F,info,pil,fill,p,y,H[1],N[1]*10**(-n/20)
modes={'DFE':(0,None),'NN2soft':(1,None),'equal':(1,ones),'learned':(1,W),'int8':(8,W),'int16':(16,W)}
def trial(arg):
 name,b,n,P,methods=arg
 F,info,pil,fill,p,y,h,noise=data(name,b,n,P)
 rows=[]
 for m in methods:
  k,w=modes[m]
  r=rx(y,p,k,w,P,F)
  v=c.forward(c.source(r,pil,fill),h,noise)
  d=rx(v,p,k,w,P,F)
  rows.append([(d!=info).sum(),np.any(d!=info,axis=1).sum()])
 return rows
if __name__=='__main__':
 start=time.time()
 with s.Pool(8) as pool:
  for name,n,P in [('Echo64',14,4096),('Echo64',12,4096),('Echo64',16,4096),('TDL-C',14,4096),('TDL-C',16,4096),('Echo64',14,2048),('Echo64',14,6144)]:
   methods=list(modes) if P==4096 else ['DFE','learned']
   z=np.array(pool.map(trial,[(name,b,n,P,methods) for b in range(200)],chunksize=2))
   F=(19776-P)//404
   np.savez_compressed(f'svc_{name}_{n}_{P}.npz',counts=z,methods=methods,frames=F)
   print(name,n,P,time.time()-start,z[:,:,0].mean(0)/(F*200),flush=True)

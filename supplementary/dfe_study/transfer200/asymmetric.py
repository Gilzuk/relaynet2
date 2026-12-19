"""Paired 14 dB simulation with a fixed realization on one hop."""
from service import *
def trial_pair(b):
 P=4096;F=38
 info=np.random.default_rng([77010,b]).choice([-1.,1.],(F,200))
 out=[]
 for f,fixed in [(70,-1),(70,1),(70,0),(300,1)]:
  x,H,N=c.inputs('Echo64',10,f,b)
  if fixed>=0:H[fixed]=np.tile(H[fixed][0],(401,1))
  pil=x[:P];fill=x[P+404*F:];t=c.source(info,pil,fill)
  p=np.r_[t[:P],np.zeros(len(t)-P)]
  y=c.forward(t,H[0],N[0]*10**(-.7))
  row=[]
  for m in ('DFE','NN2soft','learned'):
   k,w=modes[m];r=rx(y,p,k,w,P,F)
   v=c.forward(c.source(r,pil,fill),H[1],N[1]*10**(-.7))
   d=rx(v,p,k,w,P,F)
   row.append([(r!=info).sum(),(d!=info).sum(),np.any(d!=info,axis=1).sum()])
  out.append(row)
 return out
if __name__=='__main__':
 with s.Pool(8) as pool:z=np.array(pool.map(trial_pair,range(200),chunksize=2))
 np.testing.assert_array_equal(z[:,0,:,1:],np.load('svc_Echo64_14_4096.npz')['counts'][:,[0,1,3]])
 np.savez_compressed('asymmetric.npz',z=z,hz=[[70,70],[70,0],[0,70],[300,0]],methods=['DFE','NN2soft','learned'])
 print(z[:,:,:,1].mean(0)/7600)

from service import *
from teacher import observed
i=np.arange(20000);bursts=np.arange(4096,20000,2048)
mask=(i<4096)|(i%2048<512)
use=(~mask)&(i<19776)
def test(job):
 case,b=job
 t,y,h,n=observed(case,b,14)
 p=np.where(mask,t,0.)
 out=[];alarms=[]
 for k in [0,4,1,3,5]:
  r=equal(y,p,k)[0]
  v=c.forward(np.where(mask,t,r),h,n)
  e=equal(v,p,k)[0]
  z=np.where(mask,t,e)*t
  err=(z!=np.r_[1.,z[:-1]])&use
  out.append(np.packbits(err))
  alarms.append([[(a[j:j+128]!=t[j:j+128]).sum() for j in bursts] for a in [r,e]])
 return out,alarms
if __name__=='__main__':
 with s.Pool(8) as pool:
  for case in ['jump','slow','fast','fixed']:
   z,alarms=map(np.array,zip(*pool.map(test,[(case,b) for b in range(200)])))
   np.savez_compressed('replay_'+case+'.npz',bits=z,alarms=alarms)
   print(case,np.unpackbits(z,axis=2).sum(2).mean(0)/use.sum(),flush=True)

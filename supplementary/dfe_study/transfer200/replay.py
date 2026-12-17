"""Static replay of measured IIoT CIRs. Pass the original ZIP as argv[1]."""
from mobile_phase import *
import zipfile,io,hashlib,scipy.io
# https://github.com/371502200001236834/IIOT-channel-measurement-data
def prepare(path):
 global links
 assert hashlib.sha256(open(path,'rb').read()).hexdigest()=='4002eb697d4e9f381cd75c03f6005e5d5f9e686c229d663e80bc5655fbea0de1'
 z=zipfile.ZipFile(path)
 links=[]
 for file in sorted(k for k in z.namelist() if '/cir_' in k and k.endswith('.mat')):
  v,=[a for k,a in scipy.io.loadmat(io.BytesIO(z.read(file))).items() if not k.startswith('_')]
  assert v.shape==(300,100) and np.isfinite(v).all()
  delays=(np.arange(300)[None,:]-abs(v).argmax(0)[:,None])*.0016
  t=np.arange(19,-13,-1)[None,:,None]-delays[:,None,:]
  with np.errstate(invalid='ignore',divide='ignore'):
   p=np.sinc(t)*np.cos(.25*np.pi*t)/(1-(t*.5)**2)
  p[abs(t)==2]=0;p[abs(t)>12]=0
  h=np.einsum('ijk,ki->ij',p,v)
  h/=np.linalg.norm(h,axis=1)[:,None]
  assert np.isfinite(h).all()
  links.append((file.split('/')[-1],h))
 assert len(links)==6
def replay(args):
 i,b=args
 h=links[i][1]
 H=[np.tile(h[b%50+j],(401,1)) for j in (0,50)]
 g=np.random.default_rng([38244,i,b])
 x=g.choice([-1.,1.],20000)
 noise=[(g.normal(size=m)+1j*g.normal(size=m))/np.sqrt(2) for m in [20000,19995]]
 signal=channel(np.cumprod(x),H[0],np.zeros(20000,complex))
 out=[]
 for n in snrs:
  a=10**(-n/20);y=signal+a*noise[0];w=a*noise[1];row=[]
  for k in range(8):
   r=(receiver(y,b,k) if k<5 else post(rotate(y),b,k-5))[5:]
   v=channel(r,H[1],w)
   d=receiver(v,b,k) if k<5 else post(rotate(v),b,k-5)
   row.append(score(x,r,d))
  out.append(row)
 return out
if __name__=='__main__':
 prepare(sys.argv[1])
 with s.Pool(4) as pool:
  z=np.array(pool.map(replay,[(i,b) for i in range(6) for b in range(200)],chunksize=2),dtype=np.uint16).reshape(6,200,5,8,4)
  np.savez_compressed('replay.npz',counts=z,methods=methods+phase_names,snrs=snrs,files=[k for k,h in links],bits=19790)
  print(z[:,:,0,:,3].mean(1)/19790)

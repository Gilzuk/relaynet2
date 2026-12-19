import sys,importlib.resources
try: import importlib_resources
except ImportError:sys.modules['importlib_resources']=importlib.resources
from side import *
from py3gpp.nrLDPCEncode import _load_basegraph
import ctypes as ct
bg=np.ascontiguousarray(_load_basegraph(3,2),dtype=np.int32)
assert (bg>=0).sum()==197
fn=ct.CDLL('./trace.so').trace
fn.argtypes=[ct.c_void_p]*5;fn.restype=None
import inspect
scope=nr.nrLDPCDecode.__globals__.copy()
src=inspect.getsource(nr.nrLDPCDecode)
assert src.count("Zc - bm[lyr, col]")==1
exec(src.replace("Zc - bm[lyr, col]","(Zc - bm[lyr, col]) % Zc"),scope)
def run(z,u,check=False):
 rec=nr.nrRateRecoverLDPC(z,A,R,0,'QPSK',1)
 out=np.zeros((8,5),np.int32);words=np.zeros((8,1048),np.int32)
 args=[bg,rec,u.astype(np.int32),out,words]
 fn(*[a.ctypes.data for a in args])
 if check:
  for j in [1,2,4,8]:
   ref=scope["nrLDPCDecode"](rec,2,j,Algorithm='Normalized min-sum')[0][:1048,0]
   assert np.array_equal(words[j-1],ref),(j, (ref!=words[j-1]).sum(),out,ref.shape,rec.dtype)
   assert (nr.nrCRCDecode(ref.astype(int),'16')[1]==0)==out[j-1,4]
 return out
def one(b):
 g=np.random.default_rng([9261,b]);u=g.integers(2,size=A);bits=encode(u)
 pilots=[qpsk(g.integers(2,size=384)).reshape(2,96) for i in range(2)]
 masks=[nr.nrPRBS(12345+i,G).astype(int) for i in range(2)]
 x=[grid(bits,p,m) for p,m in zip(pilots,masks)]
 rows=[]
 for scs,fc in [(30,3.5e9),(120,28e9)]:
  for snr in [5,14]:
   for hop in range(2):
    y=link(x[hop],scs,fc,snr,[[6789,7789][hop],b],hop==0)
    rows.append(run(metric(y,pilots[hop],snr,masks[hop],False),u,b==0))
 return np.array(rows)
if __name__=='__main__':
 with mp.Pool(6) as pool:
  for a in range(0,2000,200):
   v=np.array(pool.map(one,range(a,a+200),chunksize=5)).reshape(200,4,2,8,5)
   np.savez_compressed('part%d.npz'%a,v=v)
   print(a,v[:,:,:,7,1].sum(),flush=True)

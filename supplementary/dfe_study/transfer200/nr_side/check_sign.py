import sys,importlib.resources,inspect
try: import importlib_resources
except ImportError: sys.modules['importlib_resources']=importlib.resources
import numpy as np
from py3gpp import nrLDPCDecode
from py3gpp.nrLDPCEncode import _load_basegraph
from count_ops import degrees
assert list((_load_basegraph(3,2)!=-1).sum(axis=1))==degrees
source=inspect.getsource(nrLDPCDecode)
term='np.matmul(S, np.diag(parity))'
assert source.count(term)==1
scope=nrLDPCDecode.__globals__.copy()
exec(source.replace(term,'S * parity[None, :]'),scope)
rng=np.random.default_rng(37408)
for j in range(32):
 a=rng.normal(size=(5600,1));a[824:896]=np.inf
 if j%3==0:a[2500:]=0
 if j%3==1:a=np.round(a,1)
 if j%3==2:a[::5]=0
 x,i=nrLDPCDecode(a,2,8,'Normalized min-sum')
 y,k=scope['nrLDPCDecode'](a,2,8,'Normalized min-sum')
 assert i==k==8 and np.array_equal(x,y)
print('32/32 synthetic input vectors identical at all 1120 hard output positions')

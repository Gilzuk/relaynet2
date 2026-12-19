"""Extract antenna 0 and physical times from DaRUS-2507, fast robot run.
CC BY 4.0. F. Euchner and M. Gauger, 2022. Transformations documented in FIELD.md.
"""
from pathlib import Path
import sys,struct,hashlib
import numpy as np
def read(path,full=True):
 if full:
  with open(path,'rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()=='cee84b444c77a95ee8c4b8678c900647'
 n=Path(path).stat().st_size//262622
 if full:assert n==32234
 times=np.empty(n);pos=np.empty((n,3));h=np.empty((n,1024),complex)
 with open(path,'rb') as f:
  for i in range(n):
   record=f.read(262622)
   assert struct.unpack_from('<Q',record)[0]==262606
   # These field tags and tensor headers apply only to the pinned public file.
   t=b'\x04time\x12\x08\x12\x06\n\x04'
   p=b'\tpos-tachy\x12&\n$\n"\x08\x02\x12\x04\x12\x02\x08\x03"\x18'
   c=b'\x03csi\x12\x9d\x80\x10\n\x99\x80\x10\n\x95\x80\x10\x08\x01\x12\r\x12\x02\x08 \x12\x03\x08\x80\x08\x12\x02\x08\x02"\x80\x80\x10'
   times[i]=struct.unpack_from('<f',record,record.index(t)+len(t))[0]
   pos[i]=np.frombuffer(record,'<f8',3,record.index(p)+len(p))
   h[i]=np.frombuffer(record,'<c8',1024,record.index(c)+len(c))
 assert np.isfinite(times).all() and np.isfinite(pos).all() and np.isfinite(h).all()
 o=np.argsort(times);dt=np.diff(times[o])
 sel=o[np.linspace(0,n-1,200,dtype=int)]
 print('N, span, min/median/max spacing (s), xyz extent (m)',n,np.ptp(times),np.percentile(dt,[0,50,100]),np.ptp(pos,axis=0))
 if full:
  assert np.all(np.diff(times[sel])>0)
  np.savez_compressed('ca02_subset.npz',record=sel,time=times[sel],pos=pos[sel],csi=h[sel].astype('complex64'))
  np.savez_compressed('ca02_track.npz',time=times[o],pos=pos[o],record=o)
if __name__=='__main__':read(sys.argv[1],'--preview' not in sys.argv)

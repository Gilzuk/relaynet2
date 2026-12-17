"""Pack the per-profile checkpoints or restore them to rebuild the tables."""
import numpy as np,json,sys
profiles=list(json.load(open('profiles.json')))
for prefix in ['mob','phase']:
 keys=[f'{name}_{f}' for name in profiles for f in [5,70,300]]
 if '--restore' in sys.argv:
  a=np.load(prefix+'_counts.npz')
  for key in keys:
   name,f=key.split('_')
   np.savez_compressed(prefix+'_'+key+'.npz',counts=a[key],profile=name,doppler=int(f),bits=19790,snrs=a['snrs'],methods=a['methods'])
 else:
  data={}
  for key in keys:
   a=np.load(prefix+'_'+key+'.npz')
   assert key==str(a['profile'])+'_'+str(a['doppler'])
   data[key]=a['counts']
  np.savez_compressed(prefix+'_counts.npz',**data,methods=a['methods'],snrs=a['snrs'],bits=19790)

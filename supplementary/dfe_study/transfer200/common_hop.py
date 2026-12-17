"""Compare three first-hop receivers using exactly the same second-hop law."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import csv
rng=np.random.default_rng(932677)
N=200
F,B=[rng.multinomial(N,np.ones(N)/N,10000)/N for _ in range(2)]
with open('common_hop.csv','w',newline='') as out:
 w=csv.writer(out)
 w.writerow(['snr_db','location','receiver','ber','difference_from_learned','paired_lo','paired_hi'])
 for n in [0,5,10,20]:
  a=np.load(f'cascade_{n}.npz')
  b=np.load(f'csi_{n}.npz')
  assert np.array_equal(a['blocks'],b['block_ids'])
  assert int(a['bits'])==int(b['bits'])==19790
  assert list(a['receivers'])==['LS','Learned']
  p=.5*(1-np.sqrt(1/(1+10**(-n/10))))
  for loc in ['relay','rayleigh','cascade']:
   idx=3 if loc=='cascade' else 0
   x=a['counts'][:,:,:,idx].astype(float)/19790
   v=b['counts'][:,list(b['modes']).index('nominal_5'),idx].astype(float)/19790
   if loc=='rayleigh':x=p+(1-2*p)*x;v=p+(1-2*p)*v
   for k,r in enumerate(['LS','Learned','Nominal Viterbi']):
    y=x[:,:,k] if k<2 else v[None,:]
    d=y-x[:,:,1]
    boot=((F@d)*B).sum(1)
    w.writerow([n,loc,r,y.mean(),d.mean(),*np.quantile(boot,[.025,.975])])

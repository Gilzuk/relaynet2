import os;os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import pandas as pd
from pathlib import Path
rows=[]
for p in sorted(Path('.').glob('urban_*_*_*.npz')):
 f=np.load(p);z=f['counts'].astype(float);assert z.shape==(3,200,12,4)
 assert np.array_equal(z[:,:,:,3],z[:,:,:,0]+z[:,:,:,1]-2*z[:,:,:,2])
 for ix,fd in enumerate(f['frequencies']):
  x=z[ix]/19790
  rng=np.random.default_rng(22901+ix)
  # Pair each mean BER contrast with the 12-unit frozen model.
  d=x[:,:,3]-x[:,3:4,3]
  q=np.quantile((rng.multinomial(200,np.ones(200)/200,10000)@d)/200,[.025,.975],axis=0)
  for i,m in enumerate(f['models']):rows.append([str(f['profile']),int(f['rate']),int(f['snr']),fd,m,*x[:,i].mean(0),d[:,i].mean(),*q[:,i]])
df=pd.DataFrame(rows,columns='profile msps snr hz receiver relay second joint dest delta_H12 lo hi'.split())
df.to_csv('urban_summary.csv',index=False)
print(df[df.snr==10].groupby(['profile','msps','receiver']).dest.mean().unstack().round(5).to_string())

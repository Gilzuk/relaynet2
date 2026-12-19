"""Paired block resampling across all SNRs and receivers for gradual Echo64."""
import numpy as np
import csv
a=np.load('codedgrid_slow.npz')
n=a['snrs']
z=a['counts'][:,:,:,1].astype(float)/7600
assert z.shape==(13,200,4)
w=np.random.default_rng(71203).multinomial(200,np.full(200,1/200),10000)
def first(x):
    return np.min(np.where(x<=.001,n[None,:,None],np.inf),axis=1)
observed=first(z.mean(1)[None])[0]
res=first((w@z.transpose(1,0,2).reshape(200,-1)).reshape(-1,13,4)/200)
assert np.isfinite(res).all()
with open('coded_margin.csv','w') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow(['chain','first_dB','delta_dB','p025_delta','p975_delta','fraction_above_baseline','pass_blocks_at_12','pass_blocks_at_14'])
    for j,chain in enumerate(a['chains']):
        delta=res[:,j]-res[:,0]
        out.writerow([chain,observed[j],observed[j]-observed[0],*np.quantile(delta,[.025,.975]),(delta>0).mean(),*((z[[4,6],:,j]<=.001).sum(1))])

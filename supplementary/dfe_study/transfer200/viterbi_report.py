"""Paired comparison of deterministic trellises with the learned feedback cascade."""
from nonlinear_viterbi import modes,np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

g=np.random.default_rng(71412)
W=g.multinomial(200,np.ones(200)/200,size=10000)/200
B=g.multinomial(200,np.ones(200)/200,size=10000)/200
rows=[]
for key in [0,5,10,20,'fresh']:
 f=np.load(f'viterbi_{key}.npz')
 a=f['counts'].astype(float)
 assert np.all(a[:,:,3]==a[:,:,0]+a[:,:,1]-2*a[:,:,2])
 t=np.load(f'cascade_{key}.npz')['counts'][:,:,:,3].astype(float)
 fresh=key=='fresh'
 n=20 if fresh else key
 assert np.array_equal(f['modes'],modes)
 assert np.array_equal(f['block_ids'],np.arange(100000,140000) if fresh else np.arange(200))
 ls,net=t.mean((0,1))/19790
 for i,name in enumerate(modes):
    e=a[:,i,3]
    vals=e.reshape(200,200) if fresh else e[None,:]
    delta=(vals-t[:,:,1])/19790
    boosts=W@delta.mean(1) if fresh else ((W@delta)*B).sum(1)
    l,h=np.quantile(boosts,[.025,.975])
    p,q,j,d=a[:,i].mean(0)/19790
    rows.append([key,n,name,len(a),int(e.sum()),ls,net,p,q,j,d,d-net,l,h,100*(1-d/net) if e.sum() else np.nan])
df=pd.DataFrame(rows,columns='sample snr_db detector blocks errors ls_dest learned_dest relay hop2 joint destination delta_vs_learned low high reduction_pct'.split())
df.to_csv('viterbi_summary.csv',index=False)
print(df[['sample','detector','errors','destination','delta_vs_learned','low','high','reduction_pct']].to_string(index=False))
r=df[df.snr_db==10]
y=[r.ls_dest.iloc[0],r.learned_dest.iloc[0],*r.destination]
names=['LS-DFE','Learned DFE','Nominal, lag 5','Nominal, full','Exact taps, blind phase','Exact taps and phase']
fig,ax=plt.subplots(figsize=(4.65,2.22),layout='constrained')
plt.rcParams['pdf.fonttype']=42
bars=ax.barh(names,np.array(y)*100,color=['#bb4e12','#155db1','#287960','#287960','#565165','#565165'])
ax.invert_yaxis()
ax.bar_label(bars,fmt='%.3f',fontsize=8,padding=3)
ax.set_xlim(0,3.36);ax.set_xlabel('Destination BER (%) at 10 dB per hop',fontsize=9)
ax.tick_params(labelsize=8);ax.spines[['top','right']].set_visible(False)
ax.set_axisbelow(True);ax.grid(axis='x',alpha=.2)
fig.savefig('viterbi.pdf',metadata={'CreationDate':None})
fig.savefig('viterbi.png',dpi=220)

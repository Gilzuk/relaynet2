from mobile_phase import *
import pandas as pd,matplotlib.pyplot as plt
from pathlib import Path
import itertools
g=np.random.default_rng(423887)
W=g.multinomial(200,np.ones(200)/200,10000)/200
def checks(z):
 assert z.shape[:2]==(200,5) and (z<=19790).all()
 assert np.array_equal(z[...,3],z[...,0]+z[...,1]-2*z[...,2])
def analyze(rows,contrasts,name,f,z,labels,boot=True):
 z=z.astype(float);checks(z)
 for j,n in enumerate(snrs):
  x=z[:,j,:,3]/19790;avg=x.mean(0)
  r=W@x if boot else None
  for k,key in enumerate(labels):
   rows.append([name,f,n,key,int(z[:,j,k,3].sum()),*z[:,j,k,:].mean(0)/19790])
  if boot:
   for k,l in itertools.combinations(range(len(labels)),2):
    contrasts.append([name,f,n,labels[k],labels[l],avg[k]-avg[l],*np.quantile(r[:,k]-r[:,l],[.025,.975])])
cols='profile fd snr receiver errors hop1 hop2 joint ber'.split()
def write(rows,contrasts,key):
 df=pd.DataFrame(rows,columns=cols)
 df.to_csv(key+'.csv',index=False)
 if contrasts:pd.DataFrame(contrasts,columns='profile fd snr first second delta lower upper'.split()).to_csv(key+'_paired.csv',index=False)
 return df
if Path('replay.npz').exists():
 z=np.load('replay.npz')
 rows=[]
 for name,u in zip(z['files'],z['counts']):analyze(rows,[],name,0,u,list(z['methods']),False)
 df=write(rows,[],'replay_summary')
 print(df[df.snr==10].pivot(index='profile',columns='receiver',values='ber').round(5))
rows=[];contrasts=[]
usephase=all(Path(f'phase_{name}_{f}.npz').exists() for name in profiles for f in freq)
labels=methods+phase_names if usephase else methods
for name in profiles:
 for f in freq:
  z=np.load(f'mob_{name}_{f}.npz')['counts']
  if usephase:z=np.concatenate((z,np.load(f'phase_{name}_{f}.npz')['counts']),axis=2)
  analyze(rows,contrasts,name,f,z,labels)
df=write(rows,contrasts,'mobile_summary')
av=df.groupby(['snr','fd','receiver']).ber.mean().unstack().reindex(columns=labels)
print(av.round(5).to_string())
p=df.pivot(index=['profile','fd','snr'],columns='receiver',values='ber')
print(p.idxmin(axis=1).value_counts())
print(p.xs(10,level='snr').idxmin(axis=1).value_counts())
plt.rcParams.update({'font.size':7,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
fig,ax=plt.subplots(1,3,figsize=(7.1,2.9),sharey=True)
for a,f in zip(ax,freq):
 t=av.xs(f,level='fd')
 for k,c,m in zip(labels,['#374760','#1671bc','#a03411','#e0a800','#00816d','#804da3','#cf4383','#696d2e'],'os^DvX+*'):
  a.plot(t.index,t[k],marker=m,label=k,color=c,ms=3.8,lw=1.1,ls='--' if '+' in k else '-')
 a.set_title(f'{f} Hz',fontsize=9,weight='bold')
 a.grid(axis='y',alpha=.24);a.set_xlabel('Per-hop SNR (dB)');a.set_xticks(t.index)
ax[0].set_ylabel('Mean destination BER')
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
fig.subplots_adjust(bottom=.33,left=.084,right=.986,top=.89,wspace=.13)
fig.savefig('mobile.pdf');fig.savefig('mobile.png',dpi=245)

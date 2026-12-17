import study
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
g=np.random.default_rng(7263)
W,B=g.multinomial(200,np.ones(200)/200,(2,10000))/200
rows=[]
for n in (0,5,10,20):
 f=np.load(f'stress_{n}.npz')
 r=f['counts'].astype(float)
 u=f['reg'].astype(float)
 for q in (r,u):assert np.array_equal(q[...,3],q[...,0]+q[...,1]-2*q[...,2])
 def add(case,name,x,d):
  rows.append([n,case,name,int(x.sum()),x.mean()/19790,d.mean()/19790,*np.quantile(d/19790,[.025,.975])])
 for j,c in enumerate(f['cases']):
  for k,name in enumerate(f['methods']):
   x=r[:,j,k,3];add(c,name,x,W@(x-r[:,j,0,3]))
 learned=np.load(f'cascade_{n}.npz')['counts'][:,:,1,3].astype(float)
 base=(W@learned*B).sum(1)
 for j,m in enumerate(f['nmse']):
  for k,a in enumerate(f['alpha']):
   x=u[:,j,k,3];add(str(m),str(a),x,B@x-base)
df=pd.DataFrame(rows,columns=['snr','case','receiver','errors','ber','bootstrap_mean_delta','lo','hi'])
df.to_csv('stress_summary.csv',index=False)
print(df[(df.snr==10)&df.receiver.isin(['track34','nominal','0.125'])].round(6).to_string(index=False))
plt.rcParams.update({'font.size':7,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
fig,(ax,b)=plt.subplots(1,2,figsize=(7.1,2.75),gridspec_kw={'width_ratios':[.85,1.35]})
t=df[df.snr==10].pivot(index='case',columns='receiver',values='ber')
a=t.loc[['-20','-15','-10','-5']]
cols=['#1d5bac','#b94814','#03816c','#794796']
for i,(k,l) in enumerate([('1.0','Raw'),('0.125','1/8 weight'),('0.0','Nominal')]):
 ax.plot(range(4),a[k],'o-',color=cols[i+1],ms=3,label=l)
ax.axhline(np.load('cascade_10.npz')['counts'][:,:,1,3].mean()/19790,ls='--',color=cols[0],label='DFE')
ax.set_xticks(range(4),a.index);ax.set_xlabel('Input tap NMSE (dB)');ax.set_ylabel('Destination BER')
ax.set_title('(a)  Shrinkage toward nominal taps',loc='left',weight='bold',fontsize=8)
for i,(k,l) in enumerate([('DFE','DFE'),('nominal','Nominal'),('blindtrack','Blind tracking'),('track34','Pilot tracking')]):
 b.plot(np.arange(8)+(i-1.5)*.15,t.loc[f['cases'],k],['o','s','^','D'][i],ms=3.7,color=cols[i],label=l)
b.set_xticks(range(8),['Ref.','0.7','0.45','Clip','Signed','Complex','¼ turn','2 turns'],rotation=33,ha='right')
b.set_title('(b)  Frozen DFE and Viterbi variants',loc='left',weight='bold',fontsize=8)
for x in [ax,b]:
 x.set_yscale('log');x.grid(axis='y',alpha=.2);x.legend(loc='upper center',bbox_to_anchor=(.5,-.33),ncol=2,frameon=False,fontsize=7)
fig.subplots_adjust(left=.086,right=.99,bottom=.38,top=.89,wspace=.28)
fig.savefig('stress.pdf');fig.savefig('stress.png',dpi=220)

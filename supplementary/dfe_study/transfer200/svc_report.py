import numpy as np,pandas as pd
from pathlib import Path
w=np.random.default_rng(61288).multinomial(200,np.full(200,.005),10000)/200
def ci(x):return [x.mean(),*np.quantile(w@x,[.025,.975])]
rows=[]
for f in sorted(Path('.').glob('svc_*.npz')):
 _,scene,n,p=f.stem.split('_');a=np.load(f);z=a['counts'];F=int(a['frames']);m=list(a['methods'])
 if p=='4096' and scene=='Echo64':
  orig=np.load('codedgrid_slow.npz')['counts'][int(n)-8]
  np.testing.assert_array_equal(z[:,[0,1,3]],orig[:,[0,1,3],1:])
 for j,method in enumerate(m):
  b=z[:,j,0]/(200*F)
  rows.append([scene,int(n),int(p),method,F,b.mean(),(b<=.001).mean(),z[:,j,1].mean()/F,(F-z[:,j,1].mean())*200/40000,*ci(b-z[:,m.index('learned'),0]/(200*F))])
df=pd.DataFrame(rows,columns='case db P method frames ber pass fer goodput delta_learned lo hi'.split())
df.to_csv('svc_summary.csv',index=False)
print(df[(df.db==14)].round(7).to_string(index=False))
a=np.load('asymmetric.npz');rows=[]
for r,(x,y) in enumerate(a['hz']):
 for j,m in enumerate(a['methods']):
  z=a['z'][:,r,j];b=z[:,1]/7600
  rows.append([x,y,m,z[:,0].mean()/7600,b.mean(),(b<=.001).mean(),z[:,2].mean()/38,*ci(b-a['z'][:,0,j,1]/7600)])
df=pd.DataFrame(rows,columns='h1 h2 method relay ber pass fer delta lo hi'.split())
df.to_csv('asym_summary.csv',index=False);print(df.round(7).to_string(index=False))
i=np.arange(20000);use=(i>=4096)&(i%2048>=512)&(i<19776)
rows=[]
for case in ['jump','slow','fixed','fast']:
 a=np.load('replay_'+case+'.npz')
 z=np.unpackbits(a['bits'],axis=2);assert z.shape==(200,5,20000)
 b=z.sum(-1)/use.sum()
 for j,m in enumerate(['DFE','DFEboost','NN','NNboost','NNreset']):
  row=[case,m,*ci(b[:,j]-b[:,0 if j<2 else 2]),b[:,j].mean(),(a['alarms'][:,j]>=24).mean()]
  for event,bound in [(7600,13700),(13700,19776)]:
   idx=np.where(use&(i>=event)&(i<bound))[0]
   ends=np.where(np.diff(idx)>1)[0]+1
   bins=[u[k:k+256] for u in np.split(idx,ends) for k in range(0,len(u)-255,256)]
   tt=np.full(200,np.nan)
   for l,r in zip(bins,bins[1:]):
    if r[0]==l[-1]+1:
     ok=(z[:,j,l].mean(1)<=.05)&(z[:,j,r].mean(1)<=.05)
     tt[ok&np.isnan(tt)]=r[-1]+1-event
   row.extend([np.isfinite(tt).sum(),np.nanmedian(tt) if np.isfinite(tt).any() else np.nan])
  rows.append(row)
df=pd.DataFrame(rows,columns='case method delta lo hi ber alarms n1 delay1 n2 delay2'.split())
df.to_csv('reset_summary.csv',index=False);print(df.head(5).round(6).to_string(index=False))
t=pd.read_csv('timing.csv');assert len(t)==1000
a=t.groupby('method').median().drop(columns='block')
a.to_csv('timing_medians.csv');print(a)
import matplotlib.pyplot as plt
fig,(ax,bx)=plt.subplots(1,2,figsize=(7,2.75),layout='constrained')
a=np.load('replay_jump.npz')
z=np.unpackbits(a['bits'],axis=2)
for j,name,color in [(2,'NN2','#646b79'),(4,'NN2 reset','#2555b0'),(1,'DFE replay','#007858')]:
 for l in range(4608,19776,2048):
  h=min(l+1536,19776)
  for k in range(l,h,128):
   m=min(h,k+128)
   ax.hlines(z[:,j,k:m].mean(),k/1000,m/1000,color=color,lw=1.45)
 ax.plot([],[],c=color,label=name)
for l in range(4096,19776,2048):ax.axvspan(l/1000,(l+512)/1000,color='gray',alpha=.14)
for l in [7.6,13.7]:ax.axvline(l,c='black',lw=.8,ls=':')
ax.legend(fontsize=7,frameon=False,ncol=3,loc='upper left',handlelength=1,columnspacing=.9)
ax.set(xlabel='Symbol index (thousands)',ylabel='Uncoded destination BER',ylim=(0,.61),xticks=[5,8,11,14,17,20])
ax.set_title('(a)  Two abrupt path changes',loc='left',fontsize=9)
q=pd.read_csv('svc_summary.csv')
for m,c,l in [('DFE','#007858','DFE + soft Viterbi'),('learned','#2555b0','NN2 + learned parity')]:
 t=q[(q['case']=='Echo64')&(q.db==14)&(q.method==m)].sort_values('P')
 bx.plot(t.P/200,t.goodput,'o-',ms=4,color=c,label=l)
bx.legend(fontsize=7,frameon=False)
bx.set(xticks=[10.24,20.48,30.72],xlabel='Pilot fraction (%)',ylabel='Correct-frame bits per slot symbol')
bx.set_title('(b)  Gradual fading, coded link',loc='left',fontsize=9)
for a in (ax,bx):
 a.grid(axis='y',alpha=.2);a.tick_params(labelsize=8);a.xaxis.label.set_size(8);a.yaxis.label.set_size(8)
fig.savefig('service_tradeoff.pdf');fig.savefig('service_tradeoff.png',dpi=160)

import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
g=np.random.default_rng(61137)
W=g.multinomial(200,np.ones(200)/200,10000)/200
def ci(x):return list(np.quantile(W@x,[.025,.975]))
def save(data,names,file):
 df=pd.DataFrame(data,columns=names.split());df.to_csv(file+'.csv',index=False);return df
rows=[];series=[]
for P,f in [(4096,5),(4096,70),(4096,300),(512,70),(2048,70)]:
 a=np.load(f'acq_{P}_{f}.npz');edges=a['edges'];z=a['counts'].astype(float)
 for i,name in enumerate(a['names']):
  for j,m in enumerate(a['models']):
   r=z[i,:,j,:,:]
   for k,(l,h) in enumerate(zip(edges,edges[1:])):
    series.append([P,f,name,m,l,h,*r[:,k,:].mean(0)/(h-l)])
   x=r[:,9:,2].sum(1)/15680
   y=z[i,:,2,9:,2].sum(1)/15680
   rows.append([P,f,name,m,x.mean(),(x-y).mean(),*ci(x-y)])
ac=save(rows,'pilots hz profile receiver ber delta_longDFE lo hi','acquisition_summary')
tr=save(series,'pilots hz profile receiver start stop relay hop2 dest','acquisition_trace')
rows=[];trace=[];cases=['slow','ETU','jump','fixed','fast']
for case in cases:
 a=np.load(f'teacher_{case}.npz');bins=a['bins'];z=a['counts'].astype(float)
 select=(bins[:-1]>=4096)&~np.isin(bins[:-1],np.arange(4096,20000,2048))
 assert np.diff(bins)[select].sum()==13632
 for k,sched in enumerate(['prefix','spread']):
  r=z[:,k,:,:,1][:,:,select].sum(2)/13632
  for j,m in enumerate(a['methods']):
   x=r[:,j]
   rows.append([case,sched,m,x.mean(),(x-r[:,0]).mean(),*ci(x-r[:,0]),(x-r[:,2]).mean(),*ci(x-r[:,2])])
   for l in np.where(select)[0]:
    trace.append([case,sched,m,bins[l],bins[l+1],*z[:,k,j,l,:].mean(0)/(bins[l+1]-bins[l])])
ts=save(rows,'case schedule method ber vs_dfe lo hi vs_self self_lo self_hi','teacher_summary')
tc=save(trace,'case schedule method start stop relay dest gate_fraction replacement_fraction','teacher_trace')
print(ts[ts.schedule=='spread'].pivot(index='case',columns='method',values='ber').round(5).to_string())
rows=[];req=[];codedrows=[]
def qos(case,method,ns,r,frame=False):
 for target in [.10,.05,.01,.001,.0001]:
  mean=r.mean(1)
  sat=np.mean(r<=target,axis=1)
  good=np.where(mean<=target)[0];q=np.where(sat>=.9)[0]
  interp=np.nan
  if len(good) and good[0]>0:
   k=good[0]
   if mean[k]>0:interp=ns[k-1]+(ns[k]-ns[k-1])*np.log(mean[k-1]/target)/np.log(mean[k-1]/mean[k])
  req.append([case,method,target,ns[good[0]] if len(good) else np.nan,interp,ns[q[0]] if len(q) else np.nan])
  for n,v,b in zip(ns,mean,sat):rows.append([case,method,target,n,v,b])
for case in cases:
 if Path(f'qos_{case}.npz').exists():
  a=np.load(f'qos_{case}.npz')
  for j,m in enumerate(a['methods']):qos(case,m,a['snrs'],a['errors'][:,:,j]/a['bits'])
 if Path(f'coded_{case}.npz').exists():
  a=np.load(f'codedgrid_{case}.npz' if case in ('ETU','slow') else f'coded_{case}.npz');z=a['counts'].astype(float)
  for j,m in enumerate(a['chains']):
   qos('coded_'+case,m,a['snrs'],z[:,:,j,1]/7600)
   for k,n in enumerate(a['snrs']):
    r=z[k,:,j,:]
    delta=(r[:,1]-z[k,:,0,1])/7600
    codedrows.append([case,n,m,r[:,0].mean()/7600,r[:,1].mean()/7600,r[:,2].mean()/38,delta.mean(),*ci(delta)])
if codedrows:save(codedrows,'case snr chain relay dest frame_error vs_dfe_soft lo hi','coded_summary')
sc=save(rows,'case method target snr ber fraction_passing','qos_curve')
qr=save(req,'case method target first_mean_db interpolated_mean_db first_90pct_db','qos_targets')
q=qr[(qr.target==.01)&qr.method.isin(['DFE','self','teacher','NN2+NN','DFE+soft'])]
print(q.round(4).to_string(index=False))
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,(a,b)=plt.subplots(1,2,figsize=(7.15,2.95))
d=tr[(tr.profile=='Echo64')&(tr.pilots==4096)&(tr.hz==70)&(tr.stop<=4096)]
for (k,c) in [('Short DFE','#555e70'),('Long linear','#a74711'),('Long DFE','#007a61'),('Long MLP4','#155cb5')]:
 r=d[d.receiver==k]
 a.plot(r.stop,r.relay,'o-',ms=3,color=c,label=k,lw=1.4)
a.set_xscale('log',base=2);a.set_xticks([32,128,512,2048,4096],['32','128','512','2048','4096']);a.set_ylabel('Relay BER');a.set_xlabel('End of pilot interval (symbols)')
a.set_title('(a)  Learning from known symbols',loc='left',fontsize=8,weight='bold')
for k,c in [('self','#155cb5'),('teacher','#b44919'),('DFE','#007a61')]:
 r=tc[(tc['case']=='jump')&(tc.schedule=='spread')&(tc.method==k)]
 for l,h,v in zip(r.start,r.stop,r.dest):b.hlines(v,l/1000,h/1000,color=c,lw=1.8)
 b.plot([],[],color=c,label={'self':'Self','teacher':'DFE labels','DFE':'DFE'}[k])
for i in range(4096,20000,2048):b.axvspan(i/1000,(i+256)/1000,color='grey',alpha=.16)
for i in [7.6,13.7]:b.axvline(i,ls=':',color='k',lw=.9)
b.set_xlabel('Symbol index (thousands)');b.set_ylabel('Destination BER');b.set_title('(b)  Abrupt first-hop changes',loc='left',fontsize=8,weight='bold')
for ax in [a,b]:
 ax.set_ylim(0,.56);ax.grid(axis='y',alpha=.21);ax.legend(loc='upper center',bbox_to_anchor=(.50,-.29),ncol=2,frameon=False,fontsize=7)
fig.subplots_adjust(left=.079,right=.985,bottom=.34,top=.89,wspace=.3)
fig.savefig('acquisition.pdf');fig.savefig('acquisition.png',dpi=260)

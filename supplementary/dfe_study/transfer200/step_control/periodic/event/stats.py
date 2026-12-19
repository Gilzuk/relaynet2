import pandas as pd,numpy as np
a=pd.read_csv('periodic.csv')
N=20000;B=15904
rows=[];results=[]
for m,g in a.groupby('method'):
 calls=g.calls if m=='Event' else B if m=='NN1' else 0
 extra={'Fixed':0,'VSS':4*(N+B),'Margin':4*B}.get(m,9*N+47*calls)
 cost=(279*N+extra-94*g.skipped).sum()/(1000*B-g.dest.sum())
 rows.append([m,np.mean(calls),g.relay.sum(),g.dest.sum(),g.relay.mean()/B,g.dest.mean()/B,cost])
rng=np.random.default_rng(4570)
for metric in ('relay','dest'):
 p=a.pivot(index='trial',columns='method',values=metric)
 assert p.shape==(1000,5)
 for m in ['Fixed','VSS','Margin','NN1']:
  x=(p.Event-p[m]).values/B
  results.append([metric,m,x.mean(),*np.quantile(rng.choice(x,(10000,1000)).mean(1),[.025,.975])])
for name,r,lab in [('summary',rows,'method calls relay_errors dest_errors relay_BER dest_BER units'),('paired',results,'metric ref delta low high')]:
 s=pd.DataFrame(r,columns=lab.split());print(s);s.to_csv(name+'.csv',index=False)

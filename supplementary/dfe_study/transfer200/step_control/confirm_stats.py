import pandas as pd,numpy as np
d=pd.read_csv('confirmation.csv')
rng=np.random.default_rng(908)
rows=[]
for metric in ['relay','dest']:
 a=d.pivot(index='trial',columns='method',values=metric)
 assert a.shape==(1000,5) and not a.isna().any().any()
 for m in ('Fixed','VSS','Margin','Affine'):
  x=(a.NN-a[m]).values/15904
  boot=np.concatenate([rng.choice(x,size=(1000,1000)).mean(1) for _ in range(20)])
  rows.append([metric,m,a[m].sum(),a.NN.sum(),a[m].mean()/15904,a.NN.mean()/15904,100*(1-a.NN.sum()/a[m].sum()),x.mean(),*np.quantile(boot,[.025,.975]),(x<0).sum(),(x==0).sum(),(x>0).sum()])
r=pd.DataFrame(rows,columns='metric baseline base_errors neural_errors base_BER neural_BER improvement_pct delta low high wins ties losses'.split())
print(r.to_string(index=False));r.to_csv('confirmation_stats.csv',index=False)

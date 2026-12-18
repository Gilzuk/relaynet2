import numpy as np,pandas as pd
d=pd.read_csv('periodic.csv').query('41000<=trial<42000')
a=pd.read_csv('event/same.csv')
c=d.merge(a,on=['trial','method'],validate='one_to_one')
assert len(c)==4000 and (c.relay_x==c.relay_y).all() and (c.dest_x==c.dest_y).all()
e=a[a.method=='Event']
s=pd.read_csv('summary.csv').query("sample=='Fresh'")[['method','calls','relay_errors','dest_errors','relay_BER','dest_BER','units']].copy()
s.loc[len(s)]=['Event',e.calls.mean(),e.relay.sum(),e.dest.sum(),e.relay.mean()/15904,e.dest.mean()/15904,(279*20000+9*20000+47*e.calls-94*e.skipped).sum()/(15904000-e.dest.sum())]
print(s.to_string(index=False));s.to_csv('matched.csv',index=False)
rng=np.random.default_rng(570)
rows=[]
for col in ['relay','dest']:
 p=pd.concat([d,e]).pivot(index='trial',columns='method',values=col)
 w=rng.multinomial(1000,np.full(1000,.001),10000)/1000
 for m in p.columns.drop('Event'):
  x=(p.Event-p[m]).values/15904
  rows.append([col,m,x.mean(),*np.quantile(w@x,[.025,.975])])
q=pd.DataFrame(rows,columns='metric reference delta low high'.split());print(q);q.to_csv('matched_intervals.csv',index=False)

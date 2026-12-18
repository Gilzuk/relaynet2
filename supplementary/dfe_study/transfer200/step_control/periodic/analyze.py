import numpy as np,pandas as pd
d=pd.read_csv('periodic.csv')
old=pd.read_csv('confirmation.csv').replace({'method':{'NN':'NN1'}})
q=old.merge(d,on=['trial','method','hz','A'],validate='one_to_one')
assert len(q)==4000
for c in ['relay','dest','skipped']:assert np.array_equal(q[c+'_x'],q[c+'_y'])
d['sample']=np.select([d.trial<41000,d.trial<42000],['Replay','Fresh'],'Nominal')
n=20000;b=15904
stats=[];contrasts=[]
rng=np.random.default_rng(691)
for (sample,hz,A),g in d.groupby(['sample','hz','A']):
 N=400 if sample=='Nominal' else 1000
 assert len(g)==N*7
 for m,h in g.groupby('method'):
  calls=0 if not m.startswith('NN') else int(np.ceil(b/int(m[2:])))
  extra={'Fixed':0,'Margin':4*b,'VSS':4*b+4*n}.get(m,9*n+47*calls)
  ops=279*n+extra-94*h.skipped
  stats.append([sample,hz,A,m,N,calls,h.mean_step.mean(),h.skipped.mean()/b,h.relay.sum(),h.dest.sum(),h.relay.mean()/b,h.dest.mean()/b,ops.sum()/(N*b-h.dest.sum())])
 for metric in ['relay','dest']:
  a=g.pivot(index='trial',columns='method',values=metric)
  assert a.shape==(N,7) and not a.isna().any().any()
  w=rng.multinomial(N,np.full(N,1/N),10000)/N
  for m in ('NN1','NN8','NN16','NN32'):
   for ref in ('Fixed','Margin','VSS','NN1'):
    if ref==m:continue
    x=(a[m]-a[ref]).values/b
    contrasts.append([sample,hz,A,metric,m,ref,100*(1-a[m].sum()/a[ref].sum()),x.mean(),*np.quantile(w@x,[.025,.975]),(x<0).sum(),(x==0).sum(),(x>0).sum()])
s=pd.DataFrame(stats,columns='sample hz A method N calls step skip_rate relay_errors dest_errors relay_BER dest_BER units'.split())
r=pd.DataFrame(contrasts,columns='sample hz A metric method reference improvement_pct delta lo hi wins ties losses'.split())
s.to_csv('summary.csv',index=False);r.to_csv('paired.csv',index=False)
print(s.query('A==.65').round(7).to_string(index=False))
print(r.query('sample=="Fresh" and metric=="relay" and reference!="VSS"').round(7).to_string(index=False))
print(s.query('sample=="Nominal"').pivot(index='method',columns='hz',values='relay_BER'))

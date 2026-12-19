import numpy as np,pandas as pd
n=20000;p=4096;b=n-p
d=pd.read_csv('trials.csv')
assert len(d)==400*5*14
# real products, adds, division, comparisons or absolute value
base=np.array([139,138,1,1])*n
extras={'Fixed':[0,0,0,0],'VSS':[2,0,0,2],'Margin':[2,0,0,2],'Affine':[5,4,0,2],'NN':[21,20,0,6]}
for m,h in d.groupby('method'):
 v=base+b*np.array(extras[m])
 if m in ('VSS','NN','Affine'):v=v+n*np.array([2,2,0,0])
 if m in ('NN','Affine'):v=v+n*np.array([1,2,0,2])
 ops=v-np.outer(h.skipped,[47,46,1,0])
 for j,label in enumerate(['mul','add','div','other']):d.loc[h.index,label]=ops[:,j]/n
 d.loc[h.index,'work']=ops.sum(1)
rng=np.random.default_rng(57131);w=rng.multinomial(400,np.full(400,.0025),10000)/400
rows=[];results=[]
for key,g in d.groupby(['length','hz','A','snr']):
 for m,h in g.groupby('method'):
  assert set(h.trial)==set(range(32000,32400)) and len(h)==400
  rows.append([*key,m,h.relay.sum(),h.dest.sum(),h.relay.mean()/b,h.dest.mean()/b,h.mean_step.mean(),h.skipped.mean()/b,*h[['mul','add','div','other']].mean(),h.work.sum()/(400*b-h.dest.sum())])
 for metric in ['relay','dest']:
  a=g.pivot(index='trial',columns='method',values=metric)
  for m in ['Fixed','VSS','Margin','Affine']:
   x=(a.NN-a[m]).values/b
   results.append([*key,m,metric,100*(1-a.NN.sum()/a[m].sum()),x.mean(),*np.quantile(w@x,[.025,.975]),(x<0).sum(),(x==0).sum(),(x>0).sum()])
s=pd.DataFrame(rows,columns='length hz A snr method relay_errors dest_errors relay_BER dest_BER mean_step skip_rate mul add div other units_per_correct_dest_bit'.split())
r=pd.DataFrame(results,columns='length hz A snr baseline metric improvement_pct delta low high wins ties losses'.split())
s.to_csv('summary.csv',index=False);r.to_csv('contrasts.csv',index=False)
print(s.query('snr==14 and length==120 and A==1.2').round(6).to_string(index=False))
print(r.query("metric=='relay' and baseline=='Margin'").round(7).to_string(index=False))
for (baseline,metric),h in r.groupby(['baseline','metric']):
 print(baseline,metric,'better',sum(h.delta<0),'CI better',sum(h.high<0),'CI worse',sum(h.low>0))

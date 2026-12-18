import numpy as np,pandas as pd
d=pd.read_csv('stream_results.csv')
base=pd.read_csv('factory_46.csv').query('length==120')
base.method=base.method.replace({'NN2soft':'NN2'})
assert len(d)==1200
j=d.merge(base,on=['method','hz','trial'],validate='one_to_one')
print('errors mismatched',sum(j.errors!=j.relay_errors))
rows=[];rng=np.random.default_rng(41)
for hz,g in d.groupby('hz'):
 p=g.pivot(index='trial',columns='method',values='correct')
 x=(p.NN2-p.DFE).values/38*100
 print(hz,'paired pp',x.mean(),np.quantile(rng.choice(x,(20000,200)).mean(1),[.025,.975]))
 for m,h in g.groupby('method'):
  for band,scs in [('FR1',15),('FR1',30),('FR1',60),('FR2',60),('FR2',120)]:
   slot=15/scs
   for guard in [0,1,2]:
    margin=guard*slot/14
    k=np.maximum(1,np.ceil((h.last_ms+margin-2)/slot))
    for n in [1,2,4,8]:
     ok=k<=n
     rows.append([hz,m,band,scs,slot,guard,n,2+n*slot-margin,ok.sum(),h.correct.size,100*ok.mean(),np.median(k),np.quantile(k,.95,method='higher'),np.median(4+k*slot),((4+k*slot)<=h.limit_ms).sum()])
a=pd.DataFrame(rows,columns='hz method band scs_khz slot_ms guard_symbols gap_slots ready_deadline_ms on_time trials pct median_slots p95_slots median_tx_end_ms tx_end_by_quarter'.split())
a.to_csv('nr_summary.csv',index=False)
print(a.query('guard_symbols==1 and gap_slots==1 and scs_khz in [30,120]').to_string(index=False))
f=pd.read_csv('stream_frames.csv')
f['residual']=f.ready_ms-(4096+404*(f.frame-1))/10000
r=f.groupby(['hz','method','trial']).residual.max().reset_index()
for scs in [30,120]:
 slot=15/scs
 r['ok']=r.residual<=2+slot-slot/14
 print('Pipelined',scs,r.groupby(['hz','method']).ok.sum())
 r.to_csv(f'pipeline_{scs}.csv',index=False)

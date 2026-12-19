import numpy as np,pandas as pd
d=pd.read_csv('trials.csv')
N=20000;P=4096;B=N-P;T=P-1024
assert len(d)==14*200*4
assert d.active.between(0,B).all()
# real products, sums, division, abs/comparisons, tanh
base=np.array([139,138,1,1,0])*N
d['ops']=0.
for name,sub in d.groupby('method'):
 r=base+np.zeros((len(sub),5))
 if name!='DFE':
  f=np.array({'NN4':[36,32,0,2,4],'Linear':[8,8,0,2,0],'Cubic':[14,9,0,2,0]}[name])
  u=np.array([49,42,0,0,0] if name=='NN4' else [9,10,0,0,0])
  r+=np.outer(sub.active+T,f)+u*T+np.array([0,0,0,2*B,0])
 d.loc[sub.index,'ops']=r.sum(1)
 for i,label in enumerate(['mul','add','div','other','tanh']):d.loc[sub.index,label]=r[:,i]
rng=np.random.default_rng(999)
w=rng.multinomial(200,np.full(200,.005),10000)/200
rows=[];delta=[]
for key,g in d.groupby(['length','hz','A','snr']):
 def get(m):return g[g.method==m].sort_values('trial').reset_index(drop=True)
 a=get('DFE');n=get('NN4')
 for m in ['DFE','Linear','NN4','Cubic']:
  h=get(m);assert np.array_equal(h.trial,np.arange(20000,20200))
  rows.append([*key,m,h.relay.sum(),h.dest.sum(),h.relay.mean()/B,h.dest.mean()/B,h.active.mean()/B,h.lock.notna().mean(),h.lock.median(),*(h[k].mean()/N for k in ['mul','add','div','other','tanh']),h.ops.sum()/(B*200-h.dest.sum())])
  if m=='NN4':continue
  for col in ['relay','dest']:
   x=(n[col]-h[col]).to_numpy()/B
   delta.append([*key,m,col,x.mean(),*np.quantile(w@x,[.025,.975]),(x<0).sum(),(x==0).sum(),(x>0).sum()])
s=pd.DataFrame(rows,columns='length hz A snr method relay_errors dest_errors relay_BER dest_BER active_fraction lock_rate median_lock mul add div other tanh units_per_correct_dest_bit'.split());s.to_csv('summary.csv',index=False)
p=pd.DataFrame(delta,columns='length hz A snr baseline metric delta low high wins ties losses'.split());p.to_csv('contrasts.csv',index=False)
print(s.query("snr==14")[['length','hz','A','method','relay_BER','dest_BER','active_fraction','units_per_correct_dest_bit']].round(6).to_string(index=False))
print(p.query("baseline=='DFE' and metric=='relay'").round(7).to_string(index=False))

"""Block-level statistics. Field entries are descriptive, not independent routes."""
from pathlib import Path
import pandas as pd,numpy as np
def summarize(file,cols):
 d=pd.read_csv(file+'_trials.csv')
 assert (d.groupby(cols).size()==200).all()
 assert not d.duplicated(cols+['trial']).any()
 assert (d.dest_errors.between(0,7600)&d.bad_frames.between(0,38)).all()
 assert ((d.bad_frames<=d.dest_errors)&(d.dest_errors<=200*d.bad_frames)).all()
 d['relay']=d.relay_errors/7600
 d['ber']=d.dest_errors/7600
 d['pass_rate']=(d.ber<=.001).astype(float)
 d['fer']=d.bad_frames/38
 d['goodput']=(38-d.bad_frames)/200
 d['severe']=(d.ber>=.1).astype(float)
 out=d.groupby(cols)[['relay','ber','pass_rate','fer','goodput','severe']].mean()
 out['median_ber']=d.groupby(cols).ber.median()
 out['worst_ber']=d.groupby(cols).ber.max()
 if file=='factory':
  boot=np.random.default_rng(71442).multinomial(200,np.full(200,.005),10000)/200
  for k,q in d.groupby(cols):
   x=q.sort_values('trial').ber.to_numpy()
   out.loc[k,['low','high']]=np.quantile(boot@x,[.025,.975])
 out.to_csv(file+'_summary.csv')
 return out
if __name__=='__main__':
 print(summarize('factory',['length','width','hz','db','method']).query('db==14 and length==120').round(6))
 if Path('ca02_trials.csv').exists():print(summarize('ca02',['normalization','db','method']).query('db==14').round(6))
if __name__=='__main__' and Path('factory_46.csv').exists():
 a=pd.concat([pd.read_csv('factory_trials.csv'),pd.read_csv('factory_358.csv')])
 b=pd.read_csv('factory_46.csv')
 keys='trial length width hz db method'.split()
 z=a.merge(b,on=keys,validate='one_to_one',suffixes=('_long','_short'))
 assert len(z)==28800 and np.allclose(z.DS_ns_long,z.DS_ns_short)
 z['sample']=np.where(z.trial<200,'initial','fresh')
 rows=[]
 rng=np.random.default_rng(1582);w=rng.multinomial(200,np.full(200,.005),10000)/200
 for k,g in z.groupby(['sample','length','width','hz','db','method']):
  assert len(g)==200
  L=g.dest_errors_long.values/7600;S=g.dest_errors_short.values/7600
  rows.append([*k,L.mean(),S.mean(),(L<=.001).mean(),(S<=.001).mean(),(S-L).mean(),*np.quantile(w@(S-L),[.025,.975]),g.bad_frames_short.mean()/38])
 pd.DataFrame(rows,columns='sample length width hz db method long_BER short_BER long_pass short_pass delta low high short_FER'.split()).to_csv('width_factory_summary.csv',index=False)
 if Path('ca02_short_trials.csv').exists():summarize('ca02_short',['normalization','db','method'])
if __name__=='__main__' and Path('factory_46.csv').exists():
 d=pd.read_csv('factory_46.csv')
 rng=np.random.default_rng(888)
 w=rng.multinomial(200,np.full(200,.005),10000)/200
 rows=[]
 for k,g in d[d.trial>=200].groupby(['length','width','hz','db']):
  p=g.pivot(index='trial',columns='method',values='dest_errors')
  x=(p.NN2soft-p.DFE).to_numpy()/7600
  rows.append([*k,p.DFE.mean()/7600,p.NN2soft.mean()/7600,x.mean(),*np.quantile(w@x,[.025,.975]),(x<0).sum(),(x==0).sum(),(x>0).sum()])
 pd.DataFrame(rows,columns='length width hz db DFE NN2soft delta lo hi wins ties losses'.split()).to_csv('short_comparison.csv',index=False)

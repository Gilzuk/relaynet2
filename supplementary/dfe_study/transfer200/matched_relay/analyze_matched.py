import pandas as pd,numpy as np
rng=np.random.default_rng(77189)
w=rng.multinomial(200,np.full(200,.005),20000)/200
for file in ['ca02_short_trials.csv','factory_46.csv']:
 d=pd.read_csv(file)
 if file.startswith('ca'):d=d.query("normalization=='common' and db==14")
 for key,v in d.groupby(['length','hz'] if 'hz' in d else ['db']):
  for col in ['relay_errors','dest_errors']:
   p=v.pivot(index='trial',columns='method',values=col)
   assert len(p)==200
   diff=(p.NN2soft-p.DFE).values
   print(key,col,p.DFE.sum(),p.NN2soft.sum(),(diff<0).sum(),(diff>0).sum(),np.round(np.quantile(w@diff/7600,[.025,.975])*1e6,2) if 'hz' in d else '-')

import numpy as np,pandas as pd,sys
n=20000;B=15904
targets=[(.001,.9),(.005,.9),(.01,.9),(.01,.8),(.02,.6)]
def front(g):
 v=g[['cost','ber']].values
 return [not np.any((v<=u).all(1)&(v<u).any(1)) for u in v]
def calc(file):
 d=pd.read_csv(file+'.csv')
 assert not d.duplicated(['tag','method','trial']).any()
 assert d.groupby(['tag','trial']).size().eq(11).all()
 assert d.dest.between(0,B).all()
 if file=='test':assert len(d)==600*11*7 and set(d.trial)==set(range(55000,55600))
 d['work']=279*n-186*d.skipped-94*d.zero
 for name,g in d.groupby('method'):
  extra=0
  if name=='Event':extra=9*n+47*g.gates
  elif name!='Fixed':
   extra=7*n+4*B
   if name.startswith('NN'):extra+=5*n+4*(B-g.skipped)+47*g.gates
   if name.startswith('Margin'):extra+=5*(B-g.skipped)+3*g.gates
  d.loc[g.index,'work']+=extra
 d['roll']=d.work-87*n+92*d.skipped
 rows=[]
 for (tag,m),a in d.groupby(['tag','method']):
  f='Neural' if m.startswith('NN') or m=='Event' else 'Classical'
  for model in ('roll','work'):
   cost=a[model].sum()/(len(a)*B-a.dest.sum())
   rows.append([tag,model,f,m,cost,a.dest.mean()/B,len(a)]+[(a.dest<=B*x).mean() for x in [.001,.005,.01,.02]])
 s=pd.DataFrame(rows,columns=['tag','model','family','method','cost','ber','n',.001,.005,.01,.02])
 s["pareto"]=False
 for key,g in s.groupby(['tag','model']):s.loc[g.index,'pareto']=front(g)
 s.to_csv(file+'_front.csv',index=False)
 return d,s
a,s=calc('calibration')
picks=[]
for (tag,model,f),g in s.groupby(['tag','model','family']):
 for x,y in targets:
  ok=g[(g.ber<=x)&(g[x]>=y)].sort_values('cost')
  picks.append([tag,model,f,x,y,ok.method.iloc[0] if len(ok) else 'none'])
p=pd.DataFrame(picks,columns='tag model family limit minimum method'.split())
if 'freeze' in sys.argv:
 p.to_csv('picks.csv',index=False)
 sys.exit()
assert p.equals(pd.read_csv('picks.csv'))
d,t=calc('test')
rng=np.random.default_rng(1337)
out=[]
for row in p.itertuples():
 tag,model,f,x,y,m=row[1:]
 if m=='none':
  out.append([*row[1:],None,None,None,None,None,'no candidate']);continue
 g=d[(d.method==m)&(d.tag==tag)]
 err=g.dest.values/B
 rate=(err<=x).mean()
 z=1.644854;N=len(err)
 low=(rate+z*z/(2*N)-z*np.sqrt(rate*(1-rate)/N+z*z/(4*N*N)))/(1+z*z/N)
 hi=np.quantile(rng.choice(err,(3000,N)).mean(1),.95)
 cost=g[model].sum()/(B*N-g.dest.sum())
 verdict='miss' if err.mean()>x or rate<y else ('pass+' if hi<=x and low>=y else 'pass')
 out.append([*row[1:],cost,err.mean(),rate,hi,low,verdict])
r=pd.DataFrame(out,columns=list(p.columns)+['cost','ber','pass_rate','upper_ber','lower_pass','status'])
r.to_csv('validation.csv',index=False)
for model in ['roll','work']:
 h=r[r.model==model];u=h[h.family=='Classical'].merge(h[h.family=='Neural'],on=['tag','limit','minimum'],suffixes=('_c','_n'))
 for k in ('c','n'):u['ok_'+k]=u['status_'+k].str.startswith('pass')
 good=u[u.ok_c & u.ok_n].copy()
 good['neural_premium_pct']=100*(good.cost_n/good.cost_c-1)
 good.to_csv('matched_'+model+'.csv',index=False)
 print(model, u.groupby(['ok_c','ok_n']).size(),good.neural_premium_pct.describe())
 print(good[['tag','limit','minimum','method_c','method_n','neural_premium_pct']].round(2).to_string(index=False))

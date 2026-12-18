import numpy as np,pandas as pd,json
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
v=np.concatenate([np.load('part%d.npz'%i)['v'] for i in range(0,2000,200)])
assert v.shape==(2000,4,2,8,5)
print('wrong CRC passes',((v[...,1]>0)&(v[...,4]==1)).sum())
r=v[:,:,0]
crc=r[:,:,:,4].astype(bool)
x=np.stack([r[:,:,0,3],r[:,:,1,3],r[:,:,1,2]],axis=-1).astype(float)
active=~crc[:,:,:2].any(-1)
target=~crc.any(-1)
ids=np.arange(2000)[:,None]
tr=active&(ids>=200)&(ids<600)
val=active&(ids>=600)&(ids<1000)
mu=x[tr].mean(0);sd=x[tr].std(0)
z=(x-mu)/sd
models={'Linear':LogisticRegression(C=1.),'MLP':MLPClassifier(hidden_layer_sizes=(4,),solver='lbfgs',alpha=1,random_state=71,max_iter=1000)}
scores={'Threshold':x[:,:,1]};weights={}
for name,m in models.items():
 m.fit(z[tr],target[tr])
 if name=='MLP':
  w=m.coefs_[0]/sd[:,None];bias=m.intercepts_[0]-mu@w
  score=(np.maximum(x@w+bias,0)@m.coefs_[1]+m.intercepts_[1])[...,0]
  weights[name]=[a.tolist() for a in (w,bias,m.coefs_[1],m.intercepts_[1])]
 else:
  w=m.coef_[0]/sd;bias=m.intercept_[0]-mu@w
  score=x@w+bias
  weights[name]=[w.tolist(),bias]
 scores[name]=score
cut={k:float(a[val&~target].max()) for k,a in scores.items()}
json.dump(dict(models=weights,cut=cut),open('weights.json','w'),indent=2)
# Model for a direct layered implementation, per iteration.
E=197*112;C=42*112
core=2*E+E+2*(E-C)+2*C+E+(E-C)+E+E+E
crc_cost=1048+3*1048+15
sy_cost=52*112+E-C+C-1
feat_one=2*1048+1047
feat_both=2*feat_one+1048+1047
print('core',core,'crc',crc_cost,'sy',sy_cost,cut)
rows=[];seed=np.random.default_rng(500)
for j,(scs,snr) in enumerate([(30,5),(30,14),(120,5),(120,14)]):
 t=r[1000:,j];dest=v[1000:,j,1,-1]
 n=len(t);i=np.arange(n);ones=np.ones(n,dtype=int)
 res={}
 for method in ['Fixed','Syndrome','CRC','Threshold','Linear','MLP']:
  drop=np.zeros(n,bool);extras=0
  if method=='Fixed':it=8*ones;checks=ones;sy=0
  elif method=='Syndrome':
   it=np.where(t[:,:,0]==0,np.arange(1,9),8).min(1);checks=ones;sy=np.minimum(it,7)
  else:
   it=np.where(t[:,:,4]==1,np.arange(1,9),8).min(1);sy=0
   if method in scores:
    active2=it>2
    drop=active2&(scores[method][1000:,j]>cut[method])
    it=np.where(drop,2,it)
    extras=active2*({'Threshold':feat_one+1,'Linear':feat_both+7,'MLP':feat_both+37}[method])
   checks=it
  accept=(t[i,it-1,4]==1)&~drop
  wrong=accept&(t[i,it-1,1]!=0)
  ok=accept&~wrong&(dest[:,1]==0)&(dest[:,4]==1)
  ops=core*it+crc_cost*checks+sy_cost*sy+extras
  res[method]=(ok,ops)
  cost=ops.sum()/(ok.sum()*1032)
  base=res['Fixed'][1].sum()/(res['Fixed'][0].sum()*1032)
  lost=(res['CRC'][0]&~ok).sum() if 'CRC' in res else 0
  rows.append([scs,snr,method,it.mean(),drop.sum(),lost,wrong.sum(),n-accept.sum()+wrong.sum(),n-ok.sum(),cost,100*(1-cost/base),it.sum()*E])
 for key in ['CRC','Threshold','Linear']:
  a,b=res['MLP'],res[key];p=seed.integers(0,n,(5000,n))
  delta=100*(a[1][p].sum(1)*b[0][p].sum(1)/(b[1][p].sum(1)*a[0][p].sum(1))-1)
  print(scs,snr,key,np.percentile(delta,[2.5,97.5]).round(2))
d=pd.DataFrame(rows,columns='scs snr method iterations drops lost_vs_crc wrong_forward relay_fail end_fail units_per_bit saved_pct edges'.split())
d.to_csv('results.csv',index=False)
print(d.drop(columns='edges').round(3).to_string(index=False))

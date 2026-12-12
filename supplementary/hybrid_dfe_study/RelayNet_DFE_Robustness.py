"""Independent sensitivity study, not original thesis code. Run alongside RelayNet_Composite_DFE.py.
All DFE coefficients fixed before new test draws; no labelled training or pilots.
Frozen MLP 3 seeds; matched MLP 1 seed per changed family. Nominal Es/N0 before compression.
"""
import RelayNet_Composite_DFE as m
import numpy as np, torch, csv, math
from torch import nn
from scipy.signal import lfilter
from scipy.stats import t
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
O=Path(__file__).resolve().parent
B=50; N=20000; BASE=(1.2,3,1.); SEEDS=[101,202,303]
MEAN=np.array([.5,.35,.25,.18,.13,.09]); HALF=np.array([.2,.15,.10,.075,.055,.04]); LOW=np.array([.3,.2,.15,.105,.075,.05])
def data(rng,n,snr,cfg):
 A,L,u=cfg; x=rng.choice([-1.,1.],n);s=np.cumprod(x);h=np.r_[1.,np.maximum(0,MEAN[:L-1]+u*HALF[:L-1]*rng.uniform(-1,1,L-1))];h/=np.linalg.norm(h)
 v=lfilter(h,[1.],s);a=v if math.isinf(A) else v/np.sqrt(1+(v/A)**2);ph=rng.uniform(0,2*np.pi);sig=np.sqrt(.5*10**(-snr/10));y=a*np.exp(1j*ph)+sig*(rng.normal(size=n)+1j*rng.normal(size=n));return x,y,np.mean(a*a)
@njit(cache=True)
def dfe(y,b):
 out=np.ones(len(y))
 for k in range(len(y)):
  z=y[k]
  for j in range(min(k,len(b))):z-=b[j]*out[k-j-1]
  out[k]=1. if z>=0 else -1.
 out[1:]=out[1:]*out[:-1].copy();return out
def netnew():return nn.Sequential(nn.Linear(22,7),nn.Tanh(),nn.Linear(7,1),nn.Tanh())
def train(cfg,seed):
 torch.set_num_threads(1);rng=np.random.default_rng(seed);torch.manual_seed(seed+1000);X=[];Y=[]
 for snr,total in zip([5,10,15],[53334,53333,53333]):
  for j in range(4):
   x,y,_=data(rng,total//4+int(j<total%4),snr,cfg);X.append(m.raw(y));Y.append(x)
 V=torch.tensor(np.concatenate(X),dtype=torch.float32);T=torch.tensor(np.concatenate(Y),dtype=torch.float32).view(-1,1)
 net=netnew();opt=torch.optim.Adam(net.parameters(),lr=.003)
 for ep in range(30):
  for j in torch.randperm(len(T)).split(1024):
   loss=(net(V[j])-T[j]).square().mean();opt.zero_grad();loss.backward();opt.step()
 return net.eval()
def configs():
 return [('SNR',v,BASE,v) for v in [0,4,8,10,12,16,20]]+[('Saturation',v,(v,3,1.),10) for v in [.45,.7,1.2,2.4,float('inf')]]+[('Taps',v,(1.2,v,1.),10) for v in [1,3,5,7]]+[('Uncertainty',v,(1.2,3,v),10) for v in [0,.5,1,1.5,2]]
def evaluate(cfg,snr,nets,matched):
 A,L,u=cfg;rows=[]
 for block in range(B):
  rng=np.random.default_rng(900000+block);x,y,p=data(rng,N,snr,cfg);noise=rng.normal(0,np.sqrt(.5*10**(-snr/10)),N);fade=np.sqrt(rng.exponential(1.,N));sl=slice(30,-5)
  ph=.5*np.angle(np.sum(y[:20]**2));z=(y*np.exp(-1j*ph)).real
  def add(name,output,seed=0):
   output=output/np.sqrt(np.mean(output**2));out=np.where(output+noise/fade>=0,1.,-1.);rows.append(dict(block=block,method=name,seed=seed,errors=int(np.count_nonzero(out[sl]!=x[sl])),bits=len(x[sl]),hop1_power=p))
  add('Differential DF',np.where(np.real(y*np.conj(np.r_[0j,y[:-1]]))>=0,1.,-1.))
  for name,b in [('DFE midpoint',MEAN[:L-1]),('DFE damped',LOW[:L-1]),('DFE fixed two taps',LOW[:2])]:
   h0=1/np.sqrt(1+np.dot(b,b));add(name,dfe(z/h0,b))
  v=torch.tensor(m.raw(y),dtype=torch.float32)
  for seed,net in zip(SEEDS,nets):
   with torch.no_grad():pred=net(v).numpy().ravel()
   add('MLP frozen soft',pred,seed);add('MLP frozen hard',np.where(pred>=0,1.,-1.),seed)
  if matched is not None:
   with torch.no_grad():pred=matched(v).numpy().ravel()
   add('MLP matched soft',pred,SEEDS[0]);add('MLP matched hard',np.where(pred>=0,1.,-1.),SEEDS[0])
 return rows
def run_group(cfg):
 torch.set_num_threads(1);nets=[]
 for seed in SEEDS:
  net=netnew();net.load_state_dict(torch.load(O/f'_robust_model_{seed}.pt',weights_only=True));nets.append(net.eval())
 matched=None if cfg==BASE else train(cfg,SEEDS[0]);out=[]
 for axis,v,c,snr in configs():
  if cfg!=c:continue
  r=evaluate(c,snr,nets,matched)
  for q in r:q.update(axis=axis,value=v,snr=snr,saturation=c[0],taps=c[1],uncertainty=c[2])
  out+=r
 print('finished',cfg,flush=True);return out
def train_base(seed):
 torch.save(train(BASE,seed).state_dict(),O/f'_robust_model_{seed}.pt');print('trained base',seed,flush=True)
def write(name,rows):
 with open(O/name,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def summarize(rows):
 import pandas as pd
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 df=pd.DataFrame(rows);df['ber']=df.errors/df.bits;df['value']=df.value.astype(float);agg=[];pairs=[]
 for (ax,val),g in df.groupby(['axis','value'],sort=False):
  a=g.groupby(['method','block']).ber.mean().unstack(0)
  for method in a:
   v=a[method];ci=t.ppf(.975,B-1)*v.std(ddof=1)/np.sqrt(B);sv=g[g.method==method].groupby('seed').ber.mean();agg.append(dict(axis=ax,value=val,method=method,ber=v.mean(),ci95=ci,seed_min=sv.min(),seed_max=sv.max(),hop1_effective_snr_db=g.snr.iloc[0]+10*np.log10(g.groupby('block').hop1_power.mean().mean())))
  for method in ['MLP frozen hard','MLP frozen soft','MLP matched hard','MLP matched soft']:
   if method not in a:continue
   for dfe_name in ['DFE damped','DFE fixed two taps','DFE midpoint']:
    d=a[method]-a[dfe_name];ci=t.ppf(.975,B-1)*d.std(ddof=1)/np.sqrt(B);pairs.append(dict(axis=ax,value=val,comparison=method+' minus '+dfe_name,delta=d.mean(),ci95=ci,lower=d.mean()-ci,upper=d.mean()+ci))
 write('RelayNet_Robustness_summary.csv',agg);write('RelayNet_Robustness_paired.csv',pairs)
 ad=pd.DataFrame(agg);fig,axs=plt.subplots(2,2,figsize=(12,8))
 for ax,axis in zip(axs.flat,['SNR','Saturation','Taps','Uncertainty']):
  g=ad[ad.axis==axis];vals=sorted(g.value.unique());pos=np.arange(len(vals))
  for method in ['Differential DF','DFE midpoint','DFE damped','DFE fixed two taps','MLP frozen hard','MLP matched hard']:
   h=g[g.method==method].set_index('value').reindex(vals);ax.plot(pos,h.ber.to_numpy(),marker='o',label=method);ax.fill_between(pos,np.maximum(1e-6,(h.ber-h.ci95).to_numpy()),(h.ber+h.ci95).to_numpy(),alpha=.10)
  ax.set_xticks(pos,['∞' if np.isinf(v) else f'{v:g}' for v in vals]);ax.set_xlabel({'SNR':'Nominal SNR per hop (dB)','Saturation':'Rapp saturation amplitude (lower = stronger)','Taps':'ISI tap count','Uncertainty':'Tap-range half-width multiplier'}[axis]);ax.set_ylabel('Destination BER');ax.set_yscale('log');ax.grid(True,alpha=.25,which='both')
 handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,fontsize=10);fig.suptitle('Fresh channel draws | no-training DFE vs 169-parameter MLP',y=.985,fontsize=15);fig.tight_layout(rect=[0,0,1,.84]);fig.savefig(O/'RelayNet_Robustness_BER.png',dpi=180)
if __name__=='__main__':
 if not all((O/f"_robust_model_{s}.pt").exists() for s in SEEDS):
  with ProcessPoolExecutor(max_workers=3) as ex:list(ex.map(train_base,SEEDS))
 cs=list(dict.fromkeys(c for _,_,c,_ in configs()));rows=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for r in ex.map(run_group,cs):rows+=r;write('RelayNet_Robustness_raw.csv',rows)
 summarize(rows)

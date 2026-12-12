"""Independent experiment based on thesis §6.3/Table 9.7, not original code.
160k synthetic labels/seed, 12 training draws, 30 epochs, three training SNRs.
50 shared test blocks x 20k DBPSK bits at 10 dB. All use common noise.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np, torch, csv
from torch import nn
from scipy.signal import lfilter
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
PS=[5,10,20,50,100,200]; SEEDS=[11,22,33]; N=20000; B=50

def data(rng,n,snr):
 x=rng.choice([-1.,1.],n);s=np.cumprod(x);h=np.array([1.,rng.uniform(.3,.7),rng.uniform(.2,.5)]);h/=np.linalg.norm(h);u=lfilter(h,[1.],s);a=u/np.sqrt(1+(u/1.2)**2);ph=rng.uniform(0,2*np.pi);sig=np.sqrt(.5*10**(-snr/10));y=a*np.exp(1j*ph)+sig*(rng.normal(size=n)+1j*rng.normal(size=n));return x,s,y,ph

def win(y):return np.lib.stride_tricks.sliding_window_view(np.pad(y,(5,5)),11)
def diff(y):return np.ascontiguousarray(win(np.real(y*np.conj(np.r_[0j,y[:-1]]))))
def raw(y):z=win(y);return np.ascontiguousarray(np.c_[z.real,z.imag])
def coh(y,ph):return np.ascontiguousarray(win((y*np.exp(-1j*ph)).real))
def fb(t):return np.c_[np.r_[1.,t[:-1]],np.r_[1.,1.,t[:-2]]]
@njit
def nlms(a,t,w,mu):
 w=w.copy()
 for i in range(len(t)):
  v=a[i];w+=mu*(t[i]-np.dot(w,v))*v/(.01+np.dot(v,v))
 return w
@njit
def decide(a,w,p1,p2,start,nfb):
 out=np.ones(len(a));out[start-1]=p1;out[start-2]=p2
 for k in range(start,len(a)):
  v=0.
  for j in range(a.shape[1]):v+=a[k,j]*w[j]
  if nfb:v+=w[a.shape[1]]*out[k-1]+w[a.shape[1]+1]*out[k-2]
  out[k]=1. if v>=0 else -1.
 return out

def train(seed, classical_only=False):
 rng=np.random.default_rng(seed);ls=[]
 for snr,total in zip([5,10,15],[53334,53333,53333]):
  for j in range(4):
   x,s,y,ph=data(rng,total//4+int(j<total%4),snr);ls.append((raw(y),diff(y),coh(y,ph),x,s,fb(x),fb(s)))
 a,d,c,x,s,bx,bs=[np.concatenate(v) for v in zip(*ls)];z=np.c_[d,bx];q=np.c_[c,bs];ix=rng.permutation(len(x));m={}
 for name,v,t in [('Diff-LMS',d,x),('Diff-DFE-LMS',z,x),('Diff-DFE-LS',z,x),('Coherent-LS',c,s),('Coherent-DFE-LS',q,s)]:
  m[name]=np.linalg.lstsq(v,t,rcond=None)[0] if name.endswith('-LS') else nlms(v[ix],t[ix],np.zeros(v.shape[1]),.02)
 if classical_only:return m
 for name,v,h in [('MLP-IQ',a,7),('MLP-differential',d,13)]:
  torch.manual_seed(seed+1000);net=nn.Sequential(nn.Linear(v.shape[1],h),nn.Tanh(),nn.Linear(h,1),nn.Tanh());opt=torch.optim.Adam(net.parameters(),lr=.003);T=torch.tensor(x,dtype=torch.float32).view(-1,1);V=torch.tensor(v,dtype=torch.float32)
  for ep in range(30):
   for j in torch.randperm(len(T)).split(1024):
    loss=(net(V[j])-T[j]).square().mean();opt.zero_grad();loss.backward();opt.step()
  m[name]=net.eval()
 return m

def evaluate(m,b,blind_only=False):
 rng=np.random.default_rng(50000+b);x,s,y,_=data(rng,N,10);noise=rng.normal(0,np.sqrt(.05),N);fade=np.sqrt(rng.exponential(1.,N));d=diff(y);a=raw(y);res=[]
 def add(name,p,u):
  u=u/np.sqrt(np.mean(u*u));out=np.where(u+noise/fade>=0,1.,-1.);sl=slice(205,-5);own=slice(max(5,p),-5);res.append((name,p,np.count_nonzero(out[sl]!=x[sl]),len(x[sl]),np.count_nonzero(out[own]!=x[own]),len(x[own])))
 if not blind_only:
  add('Differential DF',0,np.where(d[:,5]>=0,1.,-1.))
  for name in ['Diff-LMS','Diff-DFE-LMS','Diff-DFE-LS']:
   add(name,0,decide(d,m[name],1.,1.,5,2 if 'DFE' in name else 0))
  for name,v in [('MLP-IQ',a),('MLP-differential',d)]:
   with torch.no_grad():u=m[name](torch.tensor(v,dtype=torch.float32)).numpy().ravel()
   add(name+' soft',0,u);add(name+' hard',0,np.where(u>=0,1.,-1.))
 # Blind block phase estimate: E[y^2] has phase 2*phi (modulo pi).
 # Sign ambiguity cancels in differential detection. Prefix version buffers 20 samples;
 # full-block version requires the complete block before detection.
 for name,L in [('Blind warm DFE (20 samples)',20),('Blind warm DFE (full block)',N)]:
  ph=.5*np.angle(np.sum(y[:L]**2));c=coh(y,ph);sh=decide(c,m['Coherent-DFE-LS'],1.,1.,5,2);add(name,0,sh*np.r_[1.,sh[:-1]])
 if blind_only:return res
 # Pilot phase uses nominal family channel, no true test phase. Warm start
 # uses generator phase offline. Lookahead uses received samples, never future labels.
 h=np.array([1.,.5,.35]);h/=np.linalg.norm(h);ref=lfilter(h,[1.],s);ref/=np.sqrt(1+(ref/1.2)**2)
 for p in PS:
  ph=np.angle(np.vdot(ref[2:p],y[2:p]));c=coh(y,ph);z=np.c_[c,fb(s)];sl=slice(2,p)
  for name,v,w,nfb,mu in [('Pilot LMS',c,np.zeros(11),0,.5),('Pilot DFE-LMS',z,np.zeros(13),2,.5),('Warm LMS',c,m['Coherent-LS'],0,.05),('Warm DFE-LMS',z,m['Coherent-DFE-LS'],2,.05)]:
   ww=nlms(v[sl],s[sl],w,mu);sh=decide(c,ww,s[p-1],s[p-2],p,nfb);add(name,p,sh*np.r_[1.,sh[:-1]])
 return res

def write(name,r):
 with open(O/name,'w') as f:w=csv.DictWriter(f,fieldnames=r[0]);w.writeheader();w.writerows(r)
def main():
 torch.set_num_threads(1);rows=[]
 for seed in SEEDS:
  m=train(seed);print('trained',seed,flush=True)
  for b in range(B):
   for name,p,e,n,eo,no in evaluate(m,b):rows.append(dict(seed=seed,block=b,method=name,pilots=p,errors=e,bits=n,payload_errors=eo,payload_bits=no))
  print('evaluated',seed,flush=True)
 summarize(rows)
def summarize(rows):
 write('RelayNet_Composite_DFE_raw.csv',rows);agg=[]
 for name,p in sorted(set((r['method'],r['pilots']) for r in rows)):
  rr=[r for r in rows if r['method']==name and r['pilots']==p];v=np.array([np.mean([r['errors']/r['bits'] for r in rr if r['block']==b]) for b in range(B)]);sv=[np.mean([r['errors']/r['bits'] for r in rr if r['seed']==s]) for s in SEEDS];agg.append(dict(method=name,pilots=p,ber=v.mean(),ci95=2.0096*v.std(ddof=1)/np.sqrt(B),seed_min=min(sv),seed_max=max(sv),own_payload_ber=sum(r['payload_errors'] for r in rr)/sum(r['payload_bits'] for r in rr)))
 write('RelayNet_Composite_DFE_summary.csv',agg)
 fig,ax=plt.subplots(figsize=(9,5.2))
 for name in ['Pilot LMS','Pilot DFE-LMS','Warm LMS','Warm DFE-LMS','MLP-IQ soft','MLP-differential soft','Blind warm DFE (20 samples)','Blind warm DFE (full block)','Diff-DFE-LS']:
  r=[a for a in agg if a['method']==name];p=np.array([a['pilots'] for a in r]);v=np.array([a['ber'] for a in r]);err=np.array([a['ci95'] for a in r]);
  if p[0]==0:ax.axhline(v[0],ls='--',label=name+' (0 pilots)')
  else:ax.errorbar(p,v,yerr=err,marker='o',capsize=3,label=name)
 ax.set(xscale='log',yscale='log',xlabel='Known pilot symbols per block',ylabel='Destination BER (common payload)',title='Random composite channel · 10 dB per hop');ax.set_xticks(PS,PS);ax.grid(True,which='both',alpha=.25);ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(O/'RelayNet_Composite_DFE_BER.png',dpi=180)
if __name__=='__main__':main()

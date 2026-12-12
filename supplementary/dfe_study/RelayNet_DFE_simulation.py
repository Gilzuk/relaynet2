"""New independent fixed-BPSK-ISI experiment; thesis section 6.2.
No original code/checkpoints. 120k labelled windows per seed, equal 5/10/15 dB.
11 feedforward taps, 2 feedback taps, 5-symbol lookahead; known past symbols in
training, hard decisions in deployment. Fixed weights during test. Both hops
have real AWGN variance 1/(2 Es/N0); hard remodulation gives unit relay power; MLP-soft uses measured block normalization.
"""
from pathlib import Path
import numpy as np,csv
from scipy.signal import lfilter
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
h=np.array([1.,.7,.5]);h/=np.linalg.norm(h)
snrs=list(range(0,17,2));seeds=[11,22,33];mu=.005
@njit
def lms(z,t,mu):
 w=np.zeros(z.shape[1])
 for i in range(len(t)):
  e=t[i]-np.dot(w,z[i]);w+=mu*e*z[i]
 return w
@njit
def detect(y,w,b):
 o=np.ones(len(y))
 for k in range(5,len(y)-5):
  v=0.
  for j in range(11):v+=w[j]*y[k-5+j]
  for j in range(b):v+=w[11+j]*o[k-j-1]
  o[k]=1. if v>=0 else -1.
 return o

def data(rng,n,s):
 x=rng.choice(np.array([-1.,1.]),n+2);return x[2:],lfilter(h,[1.],x)[2:]+rng.normal(0,np.sqrt(.5*10**(-s/10)),n)

def train(rng):
 zz=[];tt=[]
 for s in [5,10,15]:
  x,y=data(rng,40010,s);a=np.lib.stride_tricks.sliding_window_view(y,11);zz.append(np.column_stack((a,x[4:-6],x[3:-7])));tt.append(x[5:-5])
 z=np.concatenate(zz);t=np.concatenate(tt);p=rng.permutation(len(t));return z[p],t[p]

def fit_mlp(a,t,seed):
 # 11-13-1, tanh/tanh, Adam, 25 epochs; batch 512 chosen for independent run.
 rng=np.random.default_rng(seed+10000)
 p=[rng.normal(0,1/np.sqrt(11),(11,13)),np.zeros(13),rng.normal(0,1/np.sqrt(13),(13,1)),np.zeros(1)]
 m=[np.zeros_like(v) for v in p];v=[np.zeros_like(q) for q in p];step=0
 for epoch in range(25):
  ix=rng.permutation(len(t))
  for start in range(0,len(t),512):
   j=ix[start:start+512]; x=a[j]; target=t[j,None];hidden=np.tanh(x@p[0]+p[1]);o=np.tanh(hidden@p[2]+p[3]);d=2*(o-target)*(1-o*o)/len(j);dh=(d@p[2].T)*(1-hidden*hidden);g=[x.T@dh,dh.sum(axis=0),hidden.T@d,d.sum(axis=0)];step+=1
   for q in range(4):
    m[q]=.9*m[q]+.1*g[q];v[q]=.999*v[q]+.001*g[q]**2;p[q]-=.003*(m[q]/(1-.9**step))/(np.sqrt(v[q]/(1-.999**step))+1e-8)
 return p

def mlp_predict(y,p):
 a=np.lib.stride_tricks.sliding_window_view(np.pad(y,(5,5)),11)
 return np.tanh(np.tanh(a@p[0]+p[1])@p[2]+p[3]).ravel()

def main():
 rows=[]
 for seed in seeds:
  rng=np.random.default_rng(seed);z,t=train(rng);a=np.ascontiguousarray(z[:,:11]);models={'LMS':(lms(a,t,mu),0),'DFE-LMS':(lms(z,t,mu),2),'DFE-LS':(np.linalg.lstsq(z,t,rcond=None)[0],2),'Linear-LS':(np.linalg.lstsq(a,t,rcond=None)[0],0)};mlp=fit_mlp(a,t,seed)
  for s in snrs:
   counts={k:[0,0] for k in [*models,'Slicer-DF','MLP-hard','MLP-soft']};n=0
   for j in range(10):
    x,y=data(rng,100030,s);noise=rng.normal(0,np.sqrt(.5*10**(-s/10)),len(x));sl=slice(20,-10);n+=len(x[sl]);outputs={k:detect(y,w,b) for k,(w,b) in models.items()};outputs['Slicer-DF']=np.where(y>=0,1.,-1.);u=mlp_predict(y,mlp);outputs['MLP-hard']=np.where(u>=0,1.,-1.);outputs['MLP-soft']=u/np.sqrt(np.mean(u*u))
    for k,p in outputs.items():
     q=np.where(p+noise>=0,1.,-1.);counts[k][0]+=np.count_nonzero(np.where(p[sl]>=0,1.,-1.)!=x[sl]);counts[k][1]+=np.count_nonzero(q[sl]!=x[sl])
   for k,(e1,e2) in counts.items():rows.append(dict(seed=seed,snr_db=s,method=k,bits=n,relay_errors=e1,destination_errors=e2,relay_ber=e1/n,destination_ber=e2/n))
  print('finished seed',seed,flush=True)
 def write(name,r):
  with open(OUT/name,'w') as f:w=csv.DictWriter(f,fieldnames=r[0]);w.writeheader();w.writerows(r)
 write('RelayNet_DFE_results.csv',rows);agg=[];fig,ax=plt.subplots(figsize=(9,5.4))
 for k in ['Slicer-DF','Linear-LS','LMS','DFE-LS','DFE-LMS','MLP-hard','MLP-soft']:
  vs=[]
  for s in snrs:
   r=[a for a in rows if a['method']==k and a['snr_db']==s];e=sum(a['destination_errors'] for a in r);n=sum(a['bits'] for a in r);v=e/n;vs.append(v if e else np.nan);agg.append(dict(method=k,snr_db=s,bits=n,destination_errors=e,destination_ber=v,seed_min=min(a['destination_ber'] for a in r),seed_max=max(a['destination_ber'] for a in r)))
  ax.semilogy(snrs,vs,'o-',label=k,ms=4)
 ax.semilogy([8,12,14,16],[.0065,1.456e-4,9.2e-6,1.2e-7],'k^--',label='MLP (thesis; separate run)');ax.set(xlabel='Per-hop Es/N0 (dB)',ylabel='Destination BER',title='Fixed 3-tap BPSK ISI: supplemental DFE experiment');ax.grid(True,which='both',alpha=.25);ax.legend(fontsize=9);fig.tight_layout();fig.savefig(OUT/'RelayNet_DFE_BER.png',dpi=180);write('RelayNet_DFE_summary.csv',agg)
if __name__=='__main__':main()

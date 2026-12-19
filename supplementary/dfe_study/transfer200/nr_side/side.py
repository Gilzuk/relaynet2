import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, py3gpp as nr, json,time, multiprocessing as mp,sys,pandas as pd
from pathlib import Path
A=1032;G=2304;R=449/1024;N=256;P=[2,11];D=np.delete(np.arange(14),P)
tones=np.arange(-48,48)%N
prof=np.array(json.load(open('profiles.json'))['TDL-D'])
assert nr.nrTBS('QPSK',1,8,144,R)==A
def qpsk(v):
 a=1.-2.*v.reshape(-1,2)
 return (a[:,0]+1j*a[:,1])/np.sqrt(2)
def encode(u):
 b=nr.nrCRCEncode(u,'16')
 cb=nr.nrCodeBlockSegmentLDPC(b,2)
 code=nr.nrLDPCEncode(cb,2,algo='thangaraj')
 return nr.nrRateMatchLDPC(code,G,0,'QPSK',1).ravel()
def decode(z):
 rec=nr.nrRateRecoverLDPC(z,A,R,0,'QPSK',1)
 r,_=nr.nrLDPCDecode(rec,2,8,Algorithm='Normalized min-sum')
 v,e=nr.nrCRCDecode(r[:A+16,0].astype(int),'16')
 return v.ravel(),int(np.asarray(e).item()==0)
def grid(bits,pil,scr):
 x=np.empty((14,96),complex);x[P]=pil;x[D]=qpsk(bits^scr).reshape(12,96)
 return x
def link(x,scs,fc,snr,seed,access,clean=False):
 g=np.random.default_rng(seed);fs=N*scs*1000
 cp=np.full(14,18);cp[0]+=int(2*scs/15)
 idx=np.cumsum(np.r_[0,N+cp]);f=np.zeros((14,N),complex);f[:,tones]=x
 z=np.fft.ifft(f,norm='ortho')
 tx=np.concatenate([np.r_[u[-l:],u] for u,l in zip(z,cp)])
 if clean:y=tx
 else:
  pwr=96/N;tx=tx/(1+(abs(tx)/(2*np.sqrt(pwr)))**4)**.25
  r=120*60*10/(2*(120*60+1200+600))
  if access:
   ds=(30*r+32)*10**(-9.44+.19*g.normal())
   tau=np.sort(g.exponential(3*ds,25));tau-=tau[0]
   w=np.exp(-2*tau/(3*ds))*10**(-.3*g.normal(size=25))
   keep=w>=w.max()*10**(-2.5);tau=tau[keep];w=w[keep];w/=w.sum()
   a=g.uniform(0,2*np.pi,(len(w),20));dop=fc*1.5/299792458*np.cos(g.uniform(0,2*np.pi,a.shape))
   t=(idx[:-1]+cp+N/2)/fs
   h=np.exp(1j*(a+2*np.pi*t[:,None,None]*dop)).sum(-1)*np.sqrt(w/20)
  else:
   tau=prof[0]*(26*r+14)*10**(-9.35+.15*g.normal())
   w=10**(prof[1]/10);w/=w.sum()
   v=(g.normal(size=len(w))+1j*g.normal(size=len(w)))/np.sqrt(2);v[0]=np.exp(2j*np.pi*g.random())
   h=np.tile(v*np.sqrt(w),(14,1))
  lag=np.rint(tau*fs).astype(int)
  padded=np.pad(tx,(lag.max(),0));y=np.zeros_like(tx)
  for j in np.unique(lag):
   y+=np.repeat(h[:,lag==j].sum(1),N+cp)*padded[lag.max()-j:lag.max()-j+len(tx)]
  noise=np.random.default_rng([*seed,202])
  y+=10**(-snr/20)*(noise.normal(size=len(tx))+1j*noise.normal(size=len(tx)))/np.sqrt(2)
 return np.fft.fft(np.array([y[idx[i]+cp[i]:idx[i+1]] for i in range(14)]),norm='ortho')[:,tones]
def metric(y,pil,snr,scr,neural):
 noise=10**(-snr/10)
 raw=y[P]*pil.conj()
 sm=np.array([np.convolve(np.pad(a,1,mode='edge'),[.25,.5,.25],mode='valid') for a in raw])
 t=np.clip((D-2)/9,0,1)[:,None];h=sm[0]*(1-t)+sm[1]*t
 z=y[D]*h.conj()
 def axes(x):return np.stack((x.real,x.imag),axis=-1).reshape(-1)
 score=axes(z)
 if neural:
  # Cross-fit pilots: estimate the channel with the other pilot symbol.
  hp=sm[::-1];p=axes(y[P]*hp.conj()/(abs(hp)**2+noise))
  def features(a):return np.stack([np.tanh(a),np.tanh(3*a)],axis=1)
  X=features(p)
  w=np.linalg.solve(X.T@X+20*np.eye(2),X.T@(axes(pil)-p))
  scale=abs(h)**2+noise
  score=score+(features(axes(z/scale))@w)*np.repeat(scale.ravel(),2)
 return (1.-2.*scr)*2*np.sqrt(2)*score/noise
def trial(b,clean=False):
 g=np.random.default_rng([9261,b]);u=g.integers(2,size=A);bits=encode(u)
 pilots=[qpsk(g.integers(2,size=384)).reshape(2,96) for i in range(2)]
 masks=[nr.nrPRBS(12345+i,G).astype(int) for i in range(2)]
 x=grid(bits,pilots[0],masks[0]);x2=grid(bits,pilots[1],masks[1])
 rows=[]
 for scs,fc in [(30,3.5e9),(120,28e9)]:
  for snr in ([14] if clean else [5,14]):
   y=link(x,scs,fc,snr,[6789,b],True,clean)
   y2=link(x2,scs,fc,snr,[7789,b],False,clean)
   dest,ok2=decode(metric(y2,pilots[1],snr,masks[1],False))
   for nn in g.permutation([0,1]):
    start=time.perf_counter_ns();llr=metric(y,pilots[0],snr,masks[0],nn);mid=time.perf_counter_ns()
    v,ok=decode(llr);stop=time.perf_counter_ns()
    e=int((v!=u).sum())
    if ok and e:
     wrong=link(grid(encode(v),pilots[1],masks[1]),scs,fc,snr,[7789,b],False,clean)
     final,valid=decode(metric(wrong,pilots[1],snr,masks[1],False))
    else:final,valid=dest,ok2
    fail=int(not ok or not valid or np.any(final!=u))
    if clean:assert e==0 and not fail
    rows.append((b,scs,snr,int(nn),e,1-ok,fail,(mid-start)/1e3,(stop-mid)/1e3))
 return rows
if __name__=='__main__':
 print('clean',trial(0,True),flush=True)
 with mp.Pool(6) as pool:
  a=[r for rows in pool.imap(trial,range(int(sys.argv[1]))) for r in rows]
 d=pd.DataFrame(a,columns='trial scs snr neural errors crc_fail end_fail metric_us decoder_us'.split())
 d.to_csv('nr_trials.csv',index=False)
 print(d.groupby(['scs','snr','neural']).sum()[['errors','crc_fail','end_fail']])

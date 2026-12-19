"""Snapshot replay. Read FIELD.md before interpreting the scope of this test."""
from service import *
import pandas as pd
def response(H):
 # Inverse transform all tones. Use the strongest tap as timing reference.
 z=np.fft.ifft(H)
 offsets=np.arange(115,-13,-1)
 u=offsets[:,None]-np.arange(-60,301)[None,:]/5
 pulse=np.sinc(u)*np.cos(np.pi*u/4)/np.where(abs(u)==2,1,1-(.5*u)**2)
 pulse[abs(u)>12]=0
 v=pulse@z[(np.argmax(abs(z))+np.arange(-60,301))%1024]
 return v
def block(b):
 g=np.random.default_rng([90862,b])
 P=4096;F=38
 info=np.random.default_rng([77010,b]).choice([-1.,1.],(F,200))
 x=g.choice([-1.,1.],20000)
 pil=x[:P];fill=x[P+404*F:];t=c.source(info,pil,fill)
 p=np.r_[t[:P],np.zeros(len(t)-P)]
 noise=[(g.normal(size=m)+1j*g.normal(size=m))/np.sqrt(2) for m in [20000,19995]]
 # Fixed channel within slot two, drawn independently of the measured response.
 # Use the same 120 m x 60 m hall backhaul as the factory simulation.
 from factory_link import pair
 G=pair(b,120,60,5)[1]
 out=[]
 for norm,H in [('unit',taps[b]/np.linalg.norm(taps[b])),('common',taps[b]/rms)]:
  for db in (10,14,18):
   a=10**(-db/20);y=c.forward(t,np.tile(H,(401,1)),a*noise[0])
   for method in ['DFE','NN2soft','equal','learned']:
    k,w=modes[method];r=rx(y,p,k,w,P,F)
    v=c.forward(c.source(r,pil,fill),G,noise[1]*a)
    d=rx(v,p,k,w,P,F)
    out.append([b,norm,db,method,np.linalg.norm(H)**2,(r!=info).sum(),(d!=info).sum(),(d!=info).any(1).sum()])
 return out
def run_replay(output='ca02_trials.csv'):
 global taps,rms
 a=np.load('ca02_subset.npz')
 taps=np.array([response(h) for h in a['csi']]);rms=np.sqrt(np.mean(np.sum(abs(taps)**2,axis=1)))
 assert np.isfinite(taps).all() and np.min(np.linalg.norm(taps,axis=1))>0
 rows=[]
 with s.Pool(6) as pool:
  for r in pool.map(block,range(200),chunksize=2):rows+=r
 pd.DataFrame(rows,columns='trial normalization db method power relay_errors dest_errors bad_frames'.split()).to_csv(output,index=False)
if __name__=='__main__':run_replay()

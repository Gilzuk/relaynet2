"""Reduced SISO Indoor Factory study, TR 38.901 v17.0.0 Tables 7.5-6 Part 3 and 7.8-7.
Condition on NLOS access and LOS backhaul. No antenna/polarization or spatial model.
"""
from service import *
import pandas as pd
import json
profiles=json.load(open('profiles.json'))
def project(tau,components):
 delays=tau*1e7
 K=int(np.ceil(max(delays)))+25
 u=np.arange(K-13,-13,-1)[None,:]-delays[:,None]
 a=np.sinc(u)*np.cos(np.pi*u/4)/np.where(abs(u)==2,1,1-(.5*u)**2)
 a[abs(u)>12]=0
 return np.ascontiguousarray(components@a)
def pair(b,L,B,hz):
 g=np.random.default_rng([61724,b])
 R=L*B*10/(2*(L*B+10*(L+B)))
 ds=(30*R+32)*10**(-9.44+.19*g.normal())
 tau=np.sort(g.exponential(3*ds,25));tau-=tau[0]
 power=np.exp(-tau*2/(3*ds))*10**(-.3*g.normal(size=25))
 keep=power>=power.max()*10**(-2.5)
 power=power[keep];power/=power.sum()
 phi=g.uniform(0,2*np.pi,(25,20))[keep]
 dop=hz*np.cos(g.uniform(0,2*np.pi,(25,20))[keep])
 times=np.arange(401)*5e-6
 fading=np.exp(1j*(phi+2*np.pi*dop*times[:,None,None])).sum(-1)*np.sqrt(power/20)
 H1=project(tau[keep],fading)
 d,p=np.array(profiles['TDL-D']);q=10**(p/10);q/=q.sum()
 delay=(26*R+14)*10**(-9.35+.15*g.normal())
 v=(g.standard_normal(len(q))+1j*g.standard_normal(len(q)))/np.sqrt(2)
 v[0]=np.exp(1j*g.uniform(0,2*np.pi))
 H2=np.tile(project(d*delay,(v*np.sqrt(q))[None,:]),(401,1))
 return H1,H2,ds,keep.sum()
def one(job):
 b,L,B,hz=job
 H,G,ds,npaths=pair(b,L,B,hz)
 g=np.random.default_rng([732414,b])
 x=g.choice([-1.,1.],20000)
 n1,n2=[(g.normal(size=m)+1j*g.normal(size=m))/np.sqrt(2) for m in [20000,19995]]
 P=4096;F=38;info=np.random.default_rng([77010,b]).choice([-1.,1.],(F,200))
 pil=x[:P];fill=x[P+404*F:];t=c.source(info,pil,fill)
 p=np.r_[t[:P],np.zeros(len(t)-P)]
 rows=[]
 for db in (10,14,18):
  a=10**(-db/20)
  y=c.forward(t,H,n1*a)
  for method in ['DFE','NN2soft','equal','learned']:
   k,w=modes[method];r=rx(y,p,k,w,P,F)
   v=c.forward(c.source(r,pil,fill),G,n2*a)
   d=rx(v,p,k,w,P,F)
   rows.append([b,L,B,hz,db,method,ds*1e9,npaths,(r!=info).sum(),(d!=info).sum(),(d!=info).any(1).sum()])
 return rows
if __name__=='__main__':
 rows=[]
 with s.Pool(6) as pool:
  for L,B in [(120,60),(300,150)]:
   for hz in (5,20,70):
    for r in pool.map(one,[(b,L,B,hz) for b in range(200)],chunksize=3):rows+=r
    print(L,hz,len(rows),flush=True)
 pd.DataFrame(rows,columns='trial length width hz db method DS_ns clusters relay_errors dest_errors bad_frames'.split()).to_csv('factory_trials.csv',index=False)

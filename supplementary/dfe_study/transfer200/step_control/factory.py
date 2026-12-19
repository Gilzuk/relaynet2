"""Reduced SISO Indoor Factory study, TR 38.901 v17.0.0 Tables 7.5-6 Part 3 and 7.8-7.
Condition on NLOS access and LOS backhaul. No antenna/polarization or spatial model.
"""
import numpy as np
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

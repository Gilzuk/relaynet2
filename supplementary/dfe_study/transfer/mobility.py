"""Single carrier stress tests with TS 36.101 path profiles, not LTE conformance."""
import study as st
import numpy as np
from scipy.special import j0
from multiprocessing import Pool
import subprocess,csv,gzip
profiles={
 'EPA':([0,30,70,90,110,190,410],[0,-1,-2,-3,-8,-17.2,-20.8]),
 'EVA':([0,30,150,310,370,710,1090,1730,2510],[0,-1.5,-1.4,-3.6,-.6,-9.1,-7,-12,-16.9]),
 'ETU':([0,50,120,200,230,500,1600,2300,5000],[-1,-1,-1,0,0,0,-3,-5,-7])}
n=20000; sl=slice(205,-5)
freqs=[5,70,300]
nodes=np.cos(np.pi*(np.arange(64)+.5)/64)
grid=np.arange(0,n+1,50)
waves={f:np.exp(2j*np.pi*f*nodes[:,None]*grid/1e6)/8 for f in freqs}

def pulse(delays):
    t=np.arange(-12,18)[None,:]-np.array(delays)[:,None]/1000
    with np.errstate(invalid='ignore',divide='ignore'):
        y=np.sinc(t)*np.cos(np.pi*.25*t)/(1-(.5*t)**2)
    y[abs(t)==2]=0
    y[abs(t)>12]=0
    return y

def draws(b):
    g=np.random.default_rng(27100000+b)
    x=g.choice([-1.,1.],n); s=np.cumprod(x)
    X=np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(np.pad(s,(17,12)),30)[:,::-1].T)
    a=(g.normal(size=(9,64))+1j*g.normal(size=(9,64)))/np.sqrt(2)
    w=np.sqrt(.05)*(g.normal(size=n)+1j*g.normal(size=n))
    w2=np.sqrt(.05)*g.normal(size=n)/np.sqrt(g.exponential(1.,n))
    signals={}
    for name,(delays,power) in profiles.items():
        p=10**(np.array(power)/10.)
        signals[name]=np.sqrt(p[:,None]/p.sum())*(pulse(delays)@X)
    for f in freqs:
        z=a@waves[f]
        h=np.array([np.interp(np.arange(n),grid,r) for r in z])
        for name,u in signals.items():
            v=np.einsum('ij,ij->j',h[:len(u)],u)
            y=v/np.sqrt(1+(abs(v)/1.2)**2)+w
            yield name,f,x,y,w2,h

def count(bits,x,w2):
    return [np.count_nonzero(bits!=x[sl]),np.count_nonzero(np.sign(bits+w2[sl])!=x[sl])]

def run(b):
    rows=[]; checks=[]
    for name,f,x,y,w2,h in draws(b):
        if name=='EPA':
            checks.append([b,f,np.mean(abs(h)**2)]+[np.mean((h[:,k:]*h[:,:-k].conj()).real) for k in (500,2000,10000)])
        diff=count(np.sign((y[sl]*y[204:-6].conj()).real),x,w2)
        c=st.features(y,.5*np.angle(y[:20]@y[:20]))
        for j,w in enumerate(st.weights):
            ls=np.ones(n); pc=np.ones(n)
            st.score(n,c,w,ls,pc)
            rows.append([name,f,b,4101+j,*count(ls[sl]*ls[204:-6],x,w2),
                         *count(pc[sl]*pc[204:-6],x,w2),*diff])
    return rows,checks

if __name__=='__main__':
    subprocess.run(['g++','-O3','-shared','-fPIC','score.cpp','-o','score.so'],check=True)
    assert np.allclose(pulse([0])[0],np.eye(30)[12])
    with gzip.open('mobility_counts.csv.gz','wt') as out,open('correlation.csv','w') as q,Pool(7,initializer=st.setup) as pool:
        writer=csv.writer(out); check=csv.writer(q)
        writer.writerow('profile Hz block seed ls_r ls_d pc_r pc_d diff_r diff_d'.split())
        check.writerow('block Hz power lag500 lag2000 lag10000'.split())
        for i,(rows,checks) in enumerate(pool.imap(run,range(200))):
            writer.writerows(rows);check.writerows(checks)
            if i%20==0: print(i,flush=True)

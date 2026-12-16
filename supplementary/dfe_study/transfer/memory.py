"""Run python memory.py from the transfer directory after saving the 20 model pairs."""
import study as st
import numpy as np
from scipy.special import ndtr
from scipy.signal import lfilter
from multiprocessing import Pool
import subprocess, ctypes, csv, gzip
from pathlib import Path
MEAN=np.array([.5,.35,.25,.18,.13,.09])
HALF=np.array([.2,.15,.10,.075,.055,.04])
LOW=np.array([.3,.2,.15,.105,.075,.05])
times=[0,1000,50,2] # zero encodes static
n=20000
sl=slice(205,-5)

def draws(b):
    g=np.random.default_rng(26100000+b)
    x=g.choice([-1.,1.],n); s=x.cumprod()
    innovations=g.normal(size=(6,n))
    phase=np.exp(1j*g.uniform(0,2*np.pi))
    w=np.sqrt(.05)*(g.normal(size=n)+1j*g.normal(size=n))
    w2=np.sqrt(.05)*g.normal(size=n)/np.sqrt(g.exponential(1.,n))
    prev=np.array([np.r_[np.zeros(j),s[:-j]] for j in range(1,7)])
    for T in times:
        if T:
            rho=np.exp(-1./T)
            e=innovations.copy()
            e[:,1:]*=np.sqrt(1-rho*rho)
            z=lfilter([1.],[1.,-rho],e,axis=1)
        else:
            z=innovations[:,:1]
        taps=MEAN[:,None]+HALF[:,None]*(2*ndtr(z)-1)
        for L in [3,5,7]:
            a=taps[:L-1]
            u=(s+(a*prev[:L-1]).sum(0))/np.sqrt(1+(a*a).sum(0))
            y=phase*u/np.sqrt(1+(u/1.2)**2)+w
            c=st.features(y,.5*np.angle(y[:20]@y[:20]))
            yield L,T,x,w2,c,a,u,s

def init():
    st.setup()
    global full
    full=ctypes.CDLL('./libmemory.so').full
    full.argtypes=[ctypes.c_int]*2+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]*3
    full.restype=None

def errors(dec,x,w2):
    bits=dec[sl]*dec[204:-6]
    return (np.count_nonzero(bits!=x[sl]),np.count_nonzero(np.sign(bits+w2[sl])!=x[sl]))

def run(b):
    rows=[]
    for L,T,x,w2,c,a,u,s in draws(b):
        d=LOW[:L-1]
        beta=d/np.sqrt(1+d@d)
        f=np.ones(n)
        full(n,L-1,c,beta,f)
        if b==0:
            for i in range(L-1,505):
                assert f[i]==np.sign(c[i,5]-beta@f[i-L+1:i][::-1])
        fe=errors(f,x,w2)
        for j,w in enumerate(st.weights):
            ls=np.ones(n);pc=np.ones(n)
            st.score(n,c,w,ls,pc)
            rows.append([L,T,b,j+4101,*errors(ls,x,w2),*errors(pc,x,w2),*fe])
    return rows
if __name__=='__main__':
    for src in ['score','memory']:
        subprocess.run(['g++','-O3','-shared','-fPIC',src+'.cpp','-o','lib'+src+'.so' if src=='memory' else src+'.so'],check=True)
    with gzip.open('memory_counts.csv.gz','wt') as out, Pool(7,initializer=init) as pool:
        writer=csv.writer(out)
        writer.writerow('L T block seed ls_r ls_d pc_r pc_d full_r full_d'.split())
        for i,rows in enumerate(pool.imap(run,range(200))):
            writer.writerows(rows)
            if i%20==0: print(i,flush=True)

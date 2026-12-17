"""Fit the same receiver pair on simulated tracked mobility data."""
from tracking import track,st,mo,np,Pool,csv,gzip,subprocess
from pathlib import Path
import sys
def train(i):
    X=[]; Y=[]
    for j in range(9):
        name,f,x,y,_,_=next(a for k,a in enumerate(mo.draws(2000000+9*i+j)) if k==j)
        c=st.features(y,track(y))
        s=x.cumprod()
        corr=np.cumsum(c[:,5]*s)
        corr[128:]-=corr[:-128].copy()
        target=s*np.where(corr<0,-1.,1.)
        X.append(np.c_[c,np.r_[1.,target[:-1]],np.r_[1.,1.,target[:-2]]])
        Y.append(target)
    X=np.concatenate(X); Y=np.concatenate(Y)
    ls=np.linalg.lstsq(X,Y,rcond=None)[0]
    X=X.astype('f'); Y=Y.astype('f')[:,None]
    g=np.random.default_rng(13000+i)
    w=np.concatenate([g.uniform(-1/np.sqrt(f),1/np.sqrt(f),f*h) for f,h in [(13,12),(12,1)]]).astype('f')
    U=w[:156].reshape(13,12); V=w[156:].reshape(12,1)
    m=np.zeros_like(w); v=m.copy(); step=0
    for epoch in range(30):
        order=g.permutation(len(Y))
        for start in range(0,len(order),1024):
            ix=order[start:start+1024]; a=X[ix]; b=Y[ix]
            h=np.tanh(a@U); p=np.tanh(h@V)
            d=2/len(ix)*(p-b)*(1-p*p)
            grad=np.concatenate([(a.T@((d@V.T)*(1-h*h))).ravel(),(h.T@d).ravel()])
            step+=1
            m=.9*m+.1*grad; v=.999*v+.001*grad**2
            w-=.003*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    assert np.isfinite(w).all() and step==5280
    np.savez(f'tracked_models/{i}.npz',ls=ls,U=U,V=V)
    print('trained',i,step,flush=True)

def init():
    st.setup()
    st.weights=[]
    for i in range(20):
        with np.load(f'tracked_models/{i}.npz') as f:
            st.weights.append(np.concatenate([f[k].ravel() for k in ['ls','U','V']]))

def run(b):
    rows=[]
    for name,f,x,y,w2,_ in mo.draws(1000000+b):
        c=st.features(y,track(y))
        raw=np.where(c[:,5]>=0,1.,-1.)
        for i,w in enumerate(st.weights):
            row=[name,f,b,i]
            ls=np.ones(mo.n); net=np.ones(mo.n)
            st.score(mo.n,c,w,ls,net)
            for u in (raw,ls,net):
                row.extend(mo.count(u[mo.sl]*u[204:-6],x,w2))
            rows.append(row)
    return rows

if __name__=='__main__':
    if sys.argv[1]=='train':
        Path('tracked_models').mkdir(exist_ok=True)
        with Pool(5) as pool: pool.map(train,range(20),chunksize=1)
    else:
        subprocess.run(['g++','-O3','-shared','-fPIC','score.cpp','-o','score.so'],check=True)
        with gzip.open('refit_counts.csv.gz','wt') as out,Pool(7,initializer=init) as pool:
            wr=csv.writer(out)
            wr.writerow('profile Hz block seed raw_r raw_d rls_r rls_d rpc_r rpc_d'.split())
            for i,rows in enumerate(pool.imap(run,range(200))):
                wr.writerows(rows)
                if i%20==0: print(i,flush=True)

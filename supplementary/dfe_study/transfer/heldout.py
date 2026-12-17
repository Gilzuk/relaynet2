"""Leave one profile out. Nine blocks per pair, three per Doppler."""
from tracking import track,st,mo,np,Pool,csv,gzip,subprocess
from pathlib import Path
import sys
names=list(mo.profiles)
def train(q):
    held,i=divmod(q,20)
    allowed=[u for u in range(3) if u!=held]
    X=[]; Y=[]
    for j in range(9):
        target_index=3*(j//3)+allowed[(i+j)%2]
        name,f,x,y,_,_=next(a for k,a in enumerate(mo.draws(4000000+9*q+j)) if k==target_index)
        assert name!=names[held] and f==mo.freqs[j//3]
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
    g=np.random.default_rng(18000+q)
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
    return np.concatenate([ls,U.ravel(),V.ravel()])

def init():
    st.setup()
    st.weights=np.load('heldout_fits.npz')['w']
def run(b):
    rows=[]
    for name,f,x,y,w2,_ in mo.draws(5000000+b):
        c=st.features(y,track(y))
        raw=np.where(c[:,5]>=0,1.,-1.)
        diff=mo.count(np.sign((y[mo.sl]*y[204:-6].conj()).real),x,w2)
        sliced=mo.count(raw[mo.sl]*raw[204:-6],x,w2)
        for i,w in enumerate(st.weights[names.index(name)]):
            row=[name,f,b,i,*diff,*sliced]
            ls=np.ones(mo.n); net=np.ones(mo.n)
            st.score(mo.n,c,w,ls,net)
            for u in (ls,net):
                row.extend(mo.count(u[mo.sl]*u[204:-6],x,w2))
            rows.append(row)
    return rows
if __name__=='__main__':
    if 'train' in sys.argv:
        with Pool(3) as pool:w=np.array(pool.map(train,range(60),chunksize=1)).reshape(3,20,181)
        np.savez_compressed('heldout_fits.npz',w=w,names=names)
    subprocess.run(['g++','-O3','-shared','-fPIC','score.cpp','-o','score.so'],check=True)
    with gzip.open('heldout_counts.csv.gz','wt') as out,Pool(3,initializer=init) as pool:
        wr=csv.writer(out)
        wr.writerow('profile Hz block run diff_r diff_d raw_r raw_d ls_r ls_d pc_r pc_d'.split())
        for i,rows in enumerate(pool.imap(run,range(200))):
            wr.writerows(rows)
            if i%20==0: print(i,flush=True)

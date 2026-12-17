"""Imperfect CSI for the Study D2 two-hop nonlinear Viterbi cascade."""
from nonlinear_viterbi import s,np,init,validate,decode,project,amp,mid,subprocess,time
from itertools import product
from pathlib import Path
import sys
dbs=(-30,-25,-20,-15,-10,-5)
lengths=(5,10,20,50,100,200)
modes=['oracle','exact_blind','nominal_5','nominal_full','exact_5','blind_5']
modes+=['tap'+str(u) for u in dbs]+['blind'+str(u) for u in dbs]
modes+=['phase'+str(u) for u in (5,10,20,30)]+['pilot'+str(u) for u in lengths]
fresh=['blind-20','blind-10','pilot20']
# Fixed input preamble. Initial path memory is zero. Two zero symbols separate pilots from payload.
pilot=np.random.default_rng(68152).choice([-1.,1.],200)
X=np.array([np.pad(pilot,(i,0))[:200] for i in range(3)]).T
assert np.linalg.matrix_rank(X[:5])==3
H=np.array([[1,a,b] for a,b in product(np.linspace(.3,.7,17),np.linspace(.2,.5,13))])
H/=np.linalg.norm(H,axis=1,keepdims=True)
signals=amp(H@X.T)
power=np.cumsum(signals**2,axis=1)
def estimate(y,L):
    # Profile out constant phase using the complex matched-filter output.
    a=signals[:,:L]
    c=a@y[:L].real+1j*(a@y[:L].imag)
    k=np.argmin(power[:,L-1]-2*np.abs(c))
    return H[k],np.angle(c[k])
def parameters(h,ph,snr,b,hop,keys):
    rng=np.random.default_rng(55700000+200000*hop+b)
    u=rng.normal(size=3)/np.sqrt(3);angle=rng.normal()
    v=rng.normal(size=(2,200))
    y=amp(X@h)*np.exp(1j*ph)+np.sqrt(.5*10**(-snr/10))*(v[0]+1j*v[1])
    for key in keys:
        if key in ['oracle','exact_5']:yield h,ph
        elif key in ['exact_blind','blind_5']:yield h,None
        elif key.startswith('nominal'):yield mid,None
        elif key.startswith('pilot'):yield estimate(y,int(key[5:]))
        elif key.startswith('phase'):yield h,ph+np.deg2rad(int(key[5:]))*angle
        else:
            db=int(key[key.index('-'):])
            yield h+u*10**(db/20),None if key.startswith('blind') else ph
def generate(snr,b):
    g=np.random.default_rng(25100000+b)
    x,_,y,ph=s.channel(g,20000,snr)
    g=np.random.default_rng(25100000+b);g.choice([-1.,1.],20000)
    h=np.array([1.,g.uniform(.3,.7),g.uniform(.2,.5)]);h/=np.linalg.norm(h)
    assert g.uniform(0,2*np.pi)==ph
    g=np.random.default_rng(43100000+b)
    h2=np.array([1.,g.uniform(.3,.7),g.uniform(.2,.5)]);h2/=np.linalg.norm(h2)
    ph2=g.uniform(0,2*np.pi)
    nr,ni=np.sqrt(.5*10**(-snr/10))*g.normal(size=(2,19995))
    return x,y,h,ph,h2,ph2,nr+1j*ni
def block(job):
    snr,b,extra=job
    keys=fresh if extra else modes
    x,y,h,ph,h2,ph2,noise=generate(snr,b)
    result=[]
    for key,(a,pa),(c,pc) in zip(keys,parameters(h,ph,snr,b,0,keys),parameters(h2,ph2,snr,b,1,keys)):
        lag=-1 if key in ('oracle','exact_blind','nominal_full') else 5
        if pa is None:pa=.5*np.angle(np.sum(y[:20]**2))
        t=decode(project(y,pa),a,lag)[5:]
        y2=amp(np.convolve(t,h2)[:len(t)])*np.exp(1j*ph2)+noise
        if pc is None:pc=.5*np.angle(np.sum(y2[:20]**2))
        d=decode(project(y2,pc),c,lag)
        r=t[200:-5]*t[199:-6];q=d[200:-5]*d[199:-6]
        e=r!=x[205:-5];f=q!=r
        assert np.array_equal(e^f,q!=x[205:-5])
        result.append([np.count_nonzero(t) for t in (e,f,e&f,e^f)]+[np.sum((a-h)**2),np.sum((c-h2)**2),(.5*np.angle(np.exp(2j*(pa-ph))))**2,(.5*np.angle(np.exp(2j*(pc-ph2))))**2])
    return result
if __name__=='__main__':
    subprocess.run(['g++','-O3','-march=native','-shared','-fPIC','nonlinear_viterbi.cpp','-o','trellis.so'],check=True)
    init();validate()
    for k in (0,55,110,220):
        test=signals[k]*np.exp(1j*.87)
        for L in lengths:
            hat,ph=estimate(test,L)
            np.testing.assert_allclose(hat,H[k]);assert abs(ph-.87)<1e-12
    t=time.time()
    with s.Pool(9,initializer=init) as p:
        for snr,extra in [(10,False),(0,False),(5,False),(20,False),(20,True)]:
            keys=fresh if extra else modes
            ids=np.arange(100000,140000) if extra else np.arange(200)
            z=np.array(p.map(block,[(snr,b,extra) for b in ids],chunksize=4 if not extra else 20))
            if not extra:
                old=np.load(f'viterbi_{snr}.npz')
                for j,k in enumerate(old['modes']):np.testing.assert_array_equal(z[:,keys.index(k),:4],old['counts'][:,j])
            name='fresh' if extra else str(snr)
            np.savez_compressed(f'csi_{name}.npz',snr=snr,block_ids=ids,modes=keys,counts=z[:,:,:4].astype('uint16'),squared_error=z[:,:,4:].astype('float32'),metrics=['hop1','hop2','joint','destination'],error_order=['tap1','tap2','phase1','phase2'],bits=19790)
            print(name,round(time.time()-t,2),z[:,:,3].mean(0)/19790,flush=True)

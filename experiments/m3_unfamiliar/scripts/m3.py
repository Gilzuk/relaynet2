"""M3 shared code: channels outside the training set, few pilots. Reuses the M2 receivers (linear DFE, compact network, table trellis,
ViterbiNet) and adds trellises that estimate their branch table from the pilots."""
import sys, json, time, ctypes as ct, subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT3=HERE.parent
sys.path.insert(0,str(ROOT3.parent/'m2_strong_relays'/'scripts'))
import base as B2, common as c1, train as T2
from base import np,torch
C3=json.loads((ROOT3/'config.json').read_text()); TAG3=C3['seed_tags']; L=C3['receiver_memory']; LAG=C3['lookahead']; N=C3['payload']; G=C3['tail']; NS=C3['short_packet']
S=1<<(L-1); J=2*S; CELLS=list(C3['cells']); PILOTS=C3['pilots']; TRAINP=50
assert (B2.N,B2.G,B2.LAG)==(N,G,LAG)
# rows: free entry h, history j = h|S. BITS[h,l] = symbol sent l steps ago.
BITS=np.array([[1. if (h|S)>>l&1 else -1. for l in range(L)] for h in range(S)])
def rapp(u,A): return u/np.sqrt(1+(u/A)**2)
def saleh(u): return 2.1587*u/(1+1.1517*u*u)
W0=np.array([.7,.5,.35,.25])
def draw(g,cell,k):
    """k channels: normalized taps (k x 5) and a function that applies the amplifier to a (k x m) array."""
    if cell=='familiar': a=c1.MEAN[:4]+c1.HALF[:4]*g.uniform(-1,1,(k,4)); A=np.full(k,1.2)
    elif cell=='stronger': a=W0*g.uniform(1,1.5,(k,4))*g.choice([-1.,1.],(k,4)); A=np.full(k,.5)
    else: a=W0*g.uniform(-1,1,(k,4)); A=np.exp(g.uniform(np.log(.8),np.log(3),k))
    h=np.c_[np.ones(k),a]; h/=np.linalg.norm(h,axis=1)[:,None]
    return h,(saleh if cell=='otherlaw' else lambda u:rapp(u,A[:,None]))
def make_pilot(P):
    """Among 4000 random sequences, the one with the smallest least-squares error for five linear taps."""
    g=np.random.default_rng([TAG3['pilot'],P]); best=(1e30,None)
    for _ in range(4000):
        s=g.choice([-1.,1.],P); X=np.stack([s[L-1-l:P-l] for l in range(L)],1); K=X.T@X
        if np.linalg.eigvalsh(K)[0]>1e-6:
            c=np.trace(np.linalg.inv(K))
            if c<best[0]: best=(c,s)
    return best[1]
PIL={P:make_pilot(P) for P in PILOTS}
def send(s,h,f,ph,w):
    """s: k x n symbols with an idle channel before them."""
    u=sum(h[:,[l]]*np.pad(s,((0,0),(l,0)))[:,:s.shape[1]] for l in range(L)); return np.exp(1j*ph)[:,None]*f(u)+w
def align(y,P):
    c=y[:,:P]@PIL[P]; r=c.conj()/abs(c); return np.ascontiguousarray((y*r[:,None]).real),r
def noise(g,k,n,snr): return np.sqrt(.5*10**(-snr/10))*(g.normal(size=(k,n))+1j*g.normal(size=(k,n)))
def table(h,f,ph,r): return f(h@BITS.T)*(np.exp(1j*ph)*r).real[:,None]      # true branch values after the receiver's phase correction
def symbols(g,k,P):
    x=g.choice([-1.,1.],(k,N+G)); return x,np.c_[np.tile(PIL[P],(k,1)),PIL[P][-1]*np.cumprod(x,1)]
def errors(D,X,P):
    e=D[:,P:P+N]*D[:,P-1:P+N-1]!=X[:,:N]; return np.stack([e.sum(1),e[:,:NS].sum(1)],1)
def set_pilot(P):
    """The M2 receivers read the pilot length and sequence from module globals."""
    for m in (B2,c1,T2): m.P=P; m.PILOT=PIL[P]; m.n=P+N+G
def net_dfe(z,r,step,P): return B2.run_N(z,r,p=P,step=step)[0]      # M1 binds the default pilot length (200) at import, so it is passed here
# ---- kalman trellis ----
_A=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS'); _lib=None
def build():
    subprocess.run(['g++','-O3','-march=native','-ffp-contract=off','-shared','-fPIC','kalman.cpp','-o','kalman.so'],cwd=HERE,check=True); B2.build()
def lib():
    global _lib
    if _lib is None: _lib=ct.CDLL(str(HERE/'kalman.so')); i,f=ct.c_int,ct.c_double; _lib.kalman.argtypes=[i]*5+[_A,_A,_A,_A,f,f,i,_A,_A,_A]; _lib.kalman.restype=None
    return _lib
def kalman(z,P,m,C,R,q,k0=0,freeze=0):
    d=np.empty(len(z)); mo=np.empty(S); Co=np.empty((S,S)); lib().kalman(len(z),P,L,LAG,k0,z,PIL[P],np.ascontiguousarray(m),np.ascontiguousarray(C),R,q,freeze,d,mo,Co); return d,mo,Co
# ---- pilot statistics: per free entry, the number of looks and their signed average ----
def pilot_entries(P):
    s=PIL[P]; j=B2.states(s[None],L)[0,L-1:]; return np.where(j&S,j&(S-1),(J-1-j)&(S-1)),np.where(j&S,1.,-1.)
def stats(Z,P):
    h,sg=pilot_entries(P); E=np.zeros((P-L+1,S)); E[np.arange(len(h)),h]=1; c=E.sum(0); return c,(Z[:,L-1:P]*sg)@E/np.maximum(c,1)
def sample_pilot(g,k,P,snr,cell='covered'):
    """pilot part of k frames: aligned samples and the true table"""
    h,f=draw(g,cell,k); ph=g.uniform(0,2*np.pi,k); y=send(np.tile(PIL[P],(k,1)),h,f,ph,noise(g,k,P,snr)); Z,r=align(y,P); return Z,table(h,f,ph,r)
def lmmse(Z,P,m,C,v):
    c,a=stats(Z,P); i=np.flatnonzero(c); K=C[:,i]@np.linalg.inv(C[np.ix_(i,i)]+np.diag(v/c[i])); return m+(a[:,i]-m[i])@K.T,C-K@C[i]
def mixture(Z,P,mu,v,h2):
    """Exact posterior when the prior is a Gaussian kernel of variance h2 around each stored training table."""
    c,a=stats(Z,P); i=np.flatnonzero(c); t=v/c[i]+h2; M=np.empty((len(Z),S)); C=np.empty((len(Z),S,S)); gain=np.zeros(S); gain[i]=h2/t
    for b in range(len(Z)):
        w=-.5*((mu[:,i]-a[b,i])**2/t).sum(1); w=np.exp(w-w.max()); w/=w.sum(); q=mu+gain*(a[b]-mu); k=w>1e-9; q=q[k]; w=w[k]/w[k].sum(); M[b]=w@q; e=q-M[b]; C[b]=(e*w[:,None]).T@e+np.diag(h2*(1-gain))
    return M,C
def rapp_fit(Z,P,th0,Ci,v,it=15):
    """MAP fit of five taps and log A of a Rapp law to the pilots (damped Gauss-Newton), then the table and its Laplace covariance."""
    s=PIL[P]; X=np.stack([s[L-1-l:P-l] for l in range(L)],1); y=Z[:,L-1:P]; k=len(Z); th=np.tile(th0,(k,1))
    def f(t,X):
        u=t[:,:L]@X.T; A=np.exp(t[:,L:]); r=1+(u/A)**2; g=u/np.sqrt(r); return g,np.concatenate([(r**-1.5)[:,:,None]*X[None],((u**3/A**2)*r**-1.5)[:,:,None]],2)
    obj=lambda t:((y-f(t,X)[0])**2).sum(1)/v+np.einsum('bi,ij,bj->b',t-th0,Ci,t-th0)
    lam=np.full(k,1e-2); o=obj(th)
    for _ in range(it):
        g,Jm=f(th,X); H=np.einsum('bni,bnj->bij',Jm,Jm)/v+Ci; gr=np.einsum('bni,bn->bi',Jm,y-g)/v-(th-th0)@Ci
        st=np.linalg.solve(H+lam[:,None,None]*np.einsum('bii->bi',H)[:,:,None]*np.eye(L+1),gr[:,:,None])[:,:,0]; new=th+st; new[:,L]=np.clip(new[:,L],np.log(.1),np.log(20)); on=obj(new); ok=on<o; th[ok]=new[ok]; o=np.minimum(o,on); lam=np.where(ok,lam/3,lam*5)
    _,Jm=f(th,X); Hi=np.linalg.inv(np.einsum('bni,bnj->bij',Jm,Jm)/v+Ci); g,Jt=f(th,BITS); return g,Jt@Hi@Jt.transpose(0,2,1)
# ---- neural estimator of the table: pilot averages and the LMMSE estimate in, a correction of that estimate out ----
def net_apply(w,x):
    for a,b in w[:-1]: x=np.tanh(x@a.T+b)
    return x@w[-1][0].T+w[-1][1]
def net_input(Z,P,pr,v):
    m,_=lmmse(Z,P,pr['m'],pr['C'],v); return np.c_[stats(Z,P)[1],m],m
EST=('lmmse','rapp','mixture','neural')       # estimator of the starting table
def start(kind,Z,P,pr,v):
    k=len(Z)
    if kind=='lmmse': m,C=lmmse(Z,P,pr['m'],pr['C'],v); return m,np.tile(C,(k,1,1))
    if kind=='rapp': m,C=rapp_fit(Z,P,pr['th'],pr['Ti'],v); return m,C+1e-3*np.eye(S)
    if kind=='mixture': return mixture(Z,P,pr['mu'],v,C3['kernel']**2)
    x,m=net_input(Z,P,pr,v); return m+net_apply(pr['net'],x),np.tile(pr['netC'],(k,1,1))
var=lambda snr:.5*10**(-snr/10)

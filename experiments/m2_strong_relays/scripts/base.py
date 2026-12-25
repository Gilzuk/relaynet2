"""M2 shared code. Channel, frame, pilots, scoring and the M1 receivers come from experiments/m1_pilot_selector/scripts/common.py."""
import sys, json, time, os, ctypes as ct, subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT2=HERE.parent
sys.path.insert(0,str(ROOT2.parent/'m1_pilot_selector'/'scripts'))
import common as c1
from common import np,P,N,G,n,LAG,H,FAMILIES,PILOT,fam,draw_channel,draw_noise,draw_bits,transmit,align,bit_errors,run_N
from itertools import combinations_with_replacement as cwr
import torch
torch.set_num_threads(1)
C2=json.loads((ROOT2/'config.json').read_text()); TAG2=C2['seed_tags']; GRID=C2['step_grid']; MODES=[tuple(q) for q in C2['viterbinet_online_modes']]
_A=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS'); _I=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS'); _U=np.ctypeslib.ndpointer(np.uint32,flags='C_CONTIGUOUS')
_lib=None
def build():
    subprocess.run(['g++','-O3','-march=native','-ffp-contract=off','-shared','-fPIC','strong.cpp','-o','strong.so'],cwd=HERE,check=True); c1.build()
def lib():
    global _lib
    if _lib is None:
        _lib=ct.CDLL(str(HERE/'strong.so')); i,f=ct.c_int,ct.c_double
        _lib.trellis_rec.argtypes=[i]*4+[_A,_A,_A,f,_A,_A,_A]; _lib.vdfe.argtypes=[i]*3+[_A,_A,_A,i,_I,f,_A,_A]
        _lib.viterbi_chunk.argtypes=[i]*6+[_A,_A,_U,_A]; _lib.bcjr_eq.argtypes=[i]*3+[_A]*3; _lib.bcjr_dec.argtypes=[i]+[_A]*3
        for k in ('trellis_rec','vdfe','viterbi_chunk','bcjr_eq','bcjr_dec'): getattr(_lib,k).restype=None
    return _lib
def rec_T(z,m,step=None):
    d=np.empty(n);mt=np.empty((n,1<<m['L']));r=np.empty(n); lib().trellis_rec(n,P,m['L'],LAG,z,PILOT,m['mu'],m['step_T'] if step is None else step,d,mt,r); return d,mt,r
def monomials(L,c,fb):
    v=list(range(5-c//2,5+c//2+1))+[11+i for i in range(min(fb,L-1))]
    t=[q for q in cwr(v,3) if not any(q.count(a)>=2 and a>=11 for a in q)]   # d^2 = 1 removes repeated decisions
    return np.array(t,dtype=np.int32).reshape(-1,3)
def run_V(z,m,step=None,key='V'):
    d=np.empty(n);q=np.empty(n); lib().vdfe(n,P,m['L']-1,z,PILOT,m['w_'+key],len(m['id_'+key]),np.ascontiguousarray(m['id_'+key]),m['step_'+key] if step is None else step,d,q); return d,q
# ---- ViterbiNet: 1-100-50-2^L network for p(state|z), Viterbi on -log p(state|z). p(z) is common to all branches and drops out. ----
def vn_init(L,g):
    J=1<<L; t=lambda a,b:(torch.empty(a,b).uniform_(-1/np.sqrt(b),1/np.sqrt(b),generator=g),torch.empty(1,b if False else a).uniform_(-1/np.sqrt(b),1/np.sqrt(b),generator=g)[0])
    out=[]
    for a,b in ((100,1),(50,100),(J,50)): out+=list(t(a,b))
    return out
def vn_logits(th,z):
    """th: weights with leading block dimension B; z: B x m."""
    W1,b1,W2,b2,W3,b3=th
    h=torch.sigmoid(z[:,:,None]*W1[:,None,:,0]+b1[:,None]); h=torch.relu(torch.baddbmm(b2[:,None],h,W2.transpose(1,2))); return torch.baddbmm(b3[:,None],h,W3.transpose(1,2))
def states(d,L):
    b=(d>0).astype(np.int64); j=np.zeros(b.shape,np.int64)
    for l in range(L): j[...,l:]+=b[...,:b.shape[-1]-l]<<l
    return j
def online_update(th,mom,z,y,rz,ry,n0,lr,steps,g,k):
    """Adam on the received symbols seen so far (z: B x h, y: states) mixed with stored training examples (rz, ry), which keep states
    that this frame has not visited from being forgotten. Weights: h received symbols against n0 stored ones. Each step draws k of each.
    Every received symbol is also used mirrored (-z, complementary state): the channel is odd, as the trellis table assumes too."""
    J=th[4].shape[1]; B,h=z.shape; a=h/(h+n0)
    for _ in range(steps):
        i=g.integers(0,h,k) if h>k else np.arange(h); r=g.integers(0,len(rz),k)
        x=torch.tensor(np.concatenate([z[:,i],-z[:,i],np.broadcast_to(rz[r],(B,k))],1),dtype=torch.float32)
        t=torch.tensor(np.concatenate([y[:,i],J-1-y[:,i],np.broadcast_to(ry[r],(B,k))],1))
        p=[q.detach().requires_grad_(True) for q in th]; c=torch.nn.functional.cross_entropy(vn_logits(p,x).flatten(0,1),t.flatten(),reduction='none').view(B,-1)
        gr=torch.autograd.grad((a*c[:,:2*len(i)].mean(1)+(1-a)*c[:,2*len(i):].mean(1)).sum(),p); mom['t']+=1; e=mom['t']
        for j,q in enumerate(gr):
            mom['m'][j]=.9*mom['m'][j]+.1*q; mom['v'][j]=.999*mom['v'][j]+.001*q*q
            th[j]=p[j].detach()-lr*(mom['m'][j]/(1-.9**e))/((mom['v'][j]/(1-.999**e)).sqrt()+1e-8)
    return th
def run_W(Z,m,mode=None,record=False):
    """Batch of B aligned frames. mode = (lr, n0). lr = 0: frozen. Otherwise trained on the pilots, then after every chunk on its own decisions."""
    L=m['L']; B=len(Z); S=1<<(L-1); lr,n0=m['mode_W'] if mode is None else mode; K=C2['viterbinet_chunk']; k=C2['viterbinet_online_batch']
    th=[torch.tensor(t,dtype=torch.float32).expand(B,*t.shape).clone() for t in m['W']]; mom=dict(t=0,m=[torch.zeros_like(t) for t in th],v=[torch.zeros_like(t) for t in th])
    D=np.tile(np.r_[PILOT,np.zeros(n-P)],(B,1)); g=np.random.default_rng(0)
    if lr>0: th=online_update(th,mom,Z[:,L-1:P],states(D[:,:P],L)[:,L-1:],m['rz'],m['ry'],n0,lr,C2['viterbinet_pilot_steps'],g,k)
    h=int(states(PILOT[None],L)[0,-1]); cost=np.full((B,S),1e30); cost[:,h&(S-1)]=0; path=np.zeros((B,S),np.uint32)
    path[:,h&(S-1)]=int(sum(int(PILOT[P-1-l]>0)<<l for l in range(20))); rec=np.empty((B,n-P,2*S)) if record else None
    for t in range(P,n,K):
        e=min(t+K,n)
        with torch.no_grad(): c=-torch.log_softmax(vn_logits(th,torch.tensor(Z[:,t:e],dtype=torch.float32)),2).numpy().astype(np.float64)
        if record: rec[:,t-P:e-P]=-c
        for b in range(B):
            q,p_,d=cost[b].copy(),path[b].copy(),D[b].copy(); lib().viterbi_chunk(e-t,L,LAG,t,P,n-1,np.ascontiguousarray(c[b]),q,p_,d); cost[b],path[b],D[b]=q,p_,d
        if lr>0 and e<n-G: th=online_update(th,mom,Z[:,L-1:e-LAG],states(D[:,:e-LAG],L)[:,L-1:],m['rz'],m['ry'],n0,lr,C2['viterbinet_steps_per_chunk'],g,k)
    return D,rec
def raw_llr(kind,z,m):
    """LLR before calibration. The network has a tanh output trained with squared error, so it estimates E[s|input] and its LLR is 2 atanh(q)."""
    return 2*np.arctanh(np.clip(run_N(z,m)[1],-1+1e-9,1-1e-9)) if kind=='N' else run_V(z,m,key='L')[1]
# ---- coded link ----
M=N//2
_g=np.random.default_rng(TAG2['interleaver']); PERM=_g.permutation(N); INV=np.argsort(PERM)
def encode(u):
    b=np.r_[u,np.zeros(6,int)]; o=[np.convolve(b,[int(q) for q in g])[:M]%2 for g in ('1011011','1111001')]; return np.stack(o,1).ravel()
def frame_symbols(u,g): return np.r_[PILOT,(2.*encode(u)-1)[PERM],g.choice([-1.,1.],G)]
def eq_bcjr(lp,L,La=None):
    o=np.empty(n-P); h=int(states(PILOT[None],L)[0,-1])&((1<<(L-1))-1)
    lib().bcjr_eq(n-P,L,h,np.ascontiguousarray(lp),np.zeros(n-P) if La is None else La,o); return o
def decode(Lch):
    """LLRs of the N transmitted coded symbols, in channel order. Returns info LLR and coded extrinsic in channel order."""
    Lu=np.empty(M);Le=np.empty(N); lib().bcjr_dec(M,np.ascontiguousarray(np.clip(Lch,-40,40)[INV]),Lu,Le); return Lu[:M-6],Le[PERM]
def reliability(L_,p):
    """LLR of the source symbol when the relay's symbol is wrong with probability p."""
    if p<=0: return L_
    a=np.logaddexp(np.log1p(-p)+L_,np.log(p)); b=np.logaddexp(np.log(p)+L_,np.log1p(-p)); return a-b

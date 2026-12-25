from base import *
from itertools import product
build(); out=[]; g=np.random.default_rng(3)
for L in (3,5,7):
    mu=g.normal(size=1<<L); mu=mu-mu[::-1]; m=dict(L=L,mu=mu,step_T=.02); z=g.normal(size=n); a=rec_T(z,m)[0]; b=c1.run_T(z,m)[0]; assert np.array_equal(a,b)
    # with a frozen table, the generic Viterbi must agree with the M1 trellis
    d0,mt,_=rec_T(z,m,0.); S=1<<(L-1); h=int(states(PILOT[None],L)[0,-1]); cost=np.full(S,1e30);cost[h&(S-1)]=0;path=np.zeros(S,np.uint32);path[h&(S-1)]=int(sum(int(PILOT[P-1-l]>0)<<l for l in range(20)));d=np.r_[PILOT,np.zeros(n-P)]
    for t in range(P,n,150): e=min(t+150,n); lib().viterbi_chunk(e-t,L,LAG,t,P,n-1,np.ascontiguousarray((z[t:e,None]-mt[t:e])**2),cost,path,d)
    assert np.array_equal(d,d0)
out.append('trellis equals M1; resumable Viterbi equals the trellis for L = 3, 5, 7')
for L in (3,5):   # BCJR against brute force, with priors
    K=8; lp=g.normal(size=(K,1<<L)); La=g.normal(size=K); o=np.empty(K); st=2; lib().bcjr_eq(K,L,st,lp,La,o); num=np.zeros((K,2))
    for b in product((0,1),repeat=K):
        j=st; w=0
        for t in range(K): j=((j<<1)|b[t])&((1<<L)-1); w+=lp[t,j]+b[t]*La[t]
        for t in range(K): num[t,b[t]]+=np.exp(w)
    np.testing.assert_allclose(o,np.log(num[:,1]/num[:,0]),atol=1e-9)
out.append('equalizer BCJR equals exhaustive marginals')
mm=10; Lc=g.normal(size=2*mm)*2; Lu=np.empty(mm);Le=np.empty(2*mm); lib().bcjr_dec(mm,Lc,Lu,Le); nu=np.zeros((mm,2));nc=np.zeros((2*mm,2))
for b in product((0,1),repeat=mm-6):
    u=np.r_[b,np.zeros(6,int)]; c=np.stack([np.convolve(u,[int(q) for q in v])[:mm]%2 for v in ('1011011','1111001')],1).ravel(); w=np.exp((c*Lc).sum())
    for t in range(mm): nu[t,u[t]]+=w
    for t in range(2*mm): nc[t,c[t]]+=w
np.testing.assert_allclose(Lu[:mm-6],np.log(nu[:mm-6,1]/nu[:mm-6,0]),atol=1e-8); ok=(nc>0).all(1); np.testing.assert_allclose((Le+Lc)[ok],np.log(nc[ok,1]/nc[ok,0]),atol=1e-7)
u=g.integers(0,2,M-6); s=frame_symbols(u,g); assert np.array_equal(decode(s[P:P+N]*4)[0]>0,u>0); out.append('decoder BCJR equals exhaustive marginals; clean frame decodes')
L=5; idn=monomials(L,5,6); A=10+L+len(idn); m=dict(L=L,w_V=g.normal(size=A)*.1,id_V=idn,step_V=.02); z=g.normal(size=n); d,q=run_V(z,m); w=m['w_V'].copy(); e=np.ones(n); zz=np.pad(z,5)
for k in range(500):
    x=np.r_[zz[k:k+11],[e[k-l] if k>=l else 1. for l in range(1,L)]]; x=np.r_[x,x[idn].prod(1)]; o=w@x; e[k]=PILOT[k] if k<P else (1. if o>=0 else -1.); assert abs(o-q[k])<1e-8 and e[k]==d[k]; w+=.02*(e[k]-o)/(.01+x@x)*x
out.append('Volterra DFE equals NumPy recursion')
tg=torch.Generator().manual_seed(1); mW=dict(L=3,W=[t.numpy() for t in vn_init(3,tg)],mode_W=(1e-3,300),rz=g.normal(size=2000),ry=g.integers(0,8,2000)); Z=g.normal(size=(3,n)); a,_=run_W(Z,mW); b=np.concatenate([run_W(Z[i:i+1],mW)[0] for i in range(3)]); assert np.mean(a!=b)<2e-3; Z2=Z.copy(); Z2[:,1400:]=0; c=run_W(Z2,mW)[0]; assert np.array_equal(a[:,:1390],c[:,:1390]); out.append('ViterbiNet: batch equals single frames; decisions are causal beyond the look-ahead')
(ROOT2/'logs'/'checks.txt').write_text('\n'.join(out)+'\n'); print('\n'.join(out))

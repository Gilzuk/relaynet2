"""Independent checks of the generator, the receivers and the pilot-only property. python checks.py"""
from common import *
from itertools import product
import importlib.util
build(); out=[]
# 1. channel equals the archived memory study, sample by sample
sys.path.insert(0,str(REPO/'supplementary/dfe_study/transfer'))
import memory as mem
g=np.random.default_rng(26100000+3); x=g.choice([-1.,1.],mem.n); s=x.cumprod(); inn=g.normal(size=(6,mem.n))
for L,T,_,_,c,a,u,s0 in mem.draws(3):
    b=taps_from(inn,L,T); np.testing.assert_allclose(b,a,rtol=0,atol=0) ; v=isi(s,b)
    np.testing.assert_allclose(v[6:],u[6:],atol=1e-12)
out.append('generator: taps and ISI equal transfer/memory.py for all 12 families')
# 2. noise power follows gamma = 10^(SNR/10)
w=np.concatenate([draw_noise(np.random.default_rng([1,i]),10) for i in range(300)]); r=np.mean(abs(w)**2)*10; assert abs(r-1)<.01
out.append(f'noise: mean power x gamma = {r:.4f}')
# 3. trellis equals exhaustive search with truncated look-ahead, frozen table
g=np.random.default_rng(5); q=0
for L in (3,5,7):
    for _ in range(20):
        mu=g.normal(size=1<<L); mu=mu-mu[::-1]; m=dict(L=L,mu=mu); K=10; z=g.normal(size=P+K); d,_=run_T(z,m,step=0.)
        A=np.array(list(product((-1.,1.),repeat=K))); full=np.c_[np.tile(PILOT[-L:],(len(A),1)),A]>0
        idx=sum(full[:,L-l:L-l+K]*(1<<l) for l in range(L)); cost=((z[P:]-mu[idx])**2).cumsum(1)
        ref=[A[cost[:,min(i+LAG,K-1)].argmin(),i] for i in range(K)]; np.testing.assert_array_equal(d[P:],ref); q+=1
out.append(f'trellis: {q} exhaustive searches matched')
# 4. neural DFE equals a direct NumPy recursion, with adaptation
for L in (3,5,7):
    D=10+L; m=dict(L=L,U=g.normal(size=(D,H))*.4,V=g.normal(size=H)*.5); z=g.normal(size=P+150); d,o=run_N(z,m,step=.04)
    v=m['V'].copy(); e=np.ones(len(z)); zz=np.pad(z,5)
    for k in range(len(z)):
        a=np.tanh(np.r_[zz[k:k+11],[e[k-l] if k>=l else 1. for l in range(1,L)]]@m['U']); p=np.tanh(a@v); e[k]=PILOT[k] if k<P else (1. if p>=0 else -1.)
        v+=.04*(e[k]-p)*(1-p*p)*a/(.01+a@a)
        assert abs(p-o[k])<1e-9 and e[k]==d[k]
out.append('neural DFE: matches NumPy recursion for L = 3, 5, 7')
# 5. pilot-only: payload bits and noise do not change the features; receiver never sees relay truth on hop 2
import evaluate as ev
L,T=5,50; m=dict(L=L,mu=(lambda q:q-q[::-1])(g.normal(size=1<<L)),U=g.normal(size=(15,H))*.3,V=g.normal(size=H),step_T=.02,step_N=.02)
c1=draw_channel(g,L,T); x1,s1=draw_bits(g); x2,s2=draw_bits(g); w=draw_noise(g,10); w2=w.copy(); w2[P:]=draw_noise(g,10)[P:]
ya,yb=transmit(s1,c1,w),transmit(s2,c1,w2); assert not np.array_equal(ya[P:],yb[P:])
np.testing.assert_array_equal(pilot_features(ya[:P],m),pilot_features(yb[:P],m)); out.append('features: unchanged when payload bits and payload noise change')
# 6. second hop really carries the relay decisions: noiseless-like hop 2 reproduces the relay's own errors
tr=dict(L=3,mu=None); a=np.zeros((2,n)); z=align(transmit(s1,(a,1.),w*3)); d=np.where(z>=0,1.,-1.); d[:P]=PILOT
y=transmit(d,(a,1.),np.zeros(n)); assert bit_errors(np.where(align(y)>=0,1.,-1.),x1)==bit_errors(d,x1)>0; out.append('cascade: with a clean second hop the destination repeats the relay errors')
(ROOT/'logs'/'checks.txt').write_text('\n'.join(out)+'\n'); print('\n'.join(out))

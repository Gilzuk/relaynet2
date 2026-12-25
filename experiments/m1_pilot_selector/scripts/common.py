"""Shared configuration, channel generator, receivers, features and manifests for M1."""
import os
for _k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ.setdefault(_k,'1')
import ctypes as ct, hashlib, json, platform, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from scipy.special import ndtr

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]
CFG=json.loads((ROOT/'config.json').read_text())
TAG=CFG['seed_tags']; P=CFG['pilot_length']; N=CFG['payload_bits']; G=CFG['guard_symbols']; n=P+N+G
LAG=CFG['lookahead']; H=CFG['receiver_training']['hidden']
FAMILIES=[(L,T) for L in CFG['families']['L'] for T in CFG['families']['T']]
COMBOS=['TT','TN','NT','NN']   # first letter: relay receiver, second letter: destination receiver
fam=lambda L,T:f'L{L}_T{T}'
PILOT=np.random.default_rng(TAG['pilot']).choice([-1.,1.],P)

# ---- channel: same definitions as supplementary/dfe_study/transfer/memory.py ----
MEAN=np.array([.5,.35,.25,.18,.13,.09]); HALF=np.array([.2,.15,.10,.075,.055,.04])
def taps_from(innov,L,T):
    if T:
        rho=np.exp(-1./T); e=innov.copy(); e[:,1:]*=np.sqrt(1-rho*rho)
        z=lfilter([1.],[1.,-rho],e,axis=1)
    else: z=innov[:,:1]
    return (MEAN[:,None]+HALF[:,None]*(2*ndtr(z)-1))[:L-1]
def amplify(u): return u/np.sqrt(1+(u/CFG['amplifier_A'])**2)
def isi(s,a):
    u=s.copy()
    for l in range(1,len(a)+1): u[l:]+=(a[l-1]*np.ones(len(s)))[l:]*s[:-l]
    return u/np.sqrt(1+(a*a).sum(0))
def draw_channel(g,L,T): return taps_from(g.normal(size=(6,n)),L,T),np.exp(1j*g.uniform(0,2*np.pi))
def draw_noise(g,snr): return np.sqrt(.5*10**(-snr/10))*(g.normal(size=n)+1j*g.normal(size=n))
def draw_bits(g):
    x=g.choice([-1.,1.],N+G)
    return x,np.r_[PILOT,PILOT[-1]*np.cumprod(x)]
def transmit(s,ch,w): return ch[1]*amplify(isi(s,ch[0]))+w
def align(y):
    """Phase from the known prefix only; the same estimate feeds both receivers."""
    c=y[:P]@PILOT
    return np.ascontiguousarray((y*(c.conjugate()/abs(c))).real)

# ---- receivers ----
_lib=None
def lib():
    global _lib
    if _lib is None:
        so=ROOT/'scripts'/'receivers.so'
        _lib=ct.CDLL(str(so)); A=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS'); I=ct.c_int; F=ct.c_double
        _lib.trellis.argtypes=[I,I,I,I,A,A,A,F,A,A]; _lib.ndfe.argtypes=[I,I,I,I,A,A,A,A,F,A,A]
        _lib.trellis.restype=_lib.ndfe.restype=None
    return _lib
def build():
    subprocess.run(['g++','-O3','-march=native','-ffp-contract=off','-shared','-fPIC','receivers.cpp','-o','receivers.so'],cwd=ROOT/'scripts',check=True)
def run_T(z,m,p=P,step=None):
    d=np.empty(len(z)); r=np.zeros(len(z))
    lib().trellis(len(z),p,m['L'],LAG,z,PILOT,m['mu'],m['step_T'] if step is None else step,d,r); return d,r
def run_N(z,m,p=P,step=None):
    d=np.empty(len(z)); q=np.empty(len(z))
    lib().ndfe(len(z),p,m['L']-1,H,z,PILOT,m['U'],m['V'],m['step_N'] if step is None else step,d,q); return d,q
RX=dict(T=run_T,N=run_N)
def load(L,T,fit):
    m={'L':L}
    t=np.load(ROOT/'checkpoints'/f'trellis_{fam(L,T)}_fit{fit}.npz'); u=np.load(ROOT/'checkpoints'/f'ndfe_{fam(L,T)}_fit{fit}.npz')
    m.update(mu=t['mu'].astype(float),step_T=float(t['step']),U=np.ascontiguousarray(u['U'],float),V=np.ascontiguousarray(u['V'],float),step_N=float(u['step']))
    return m
def bit_errors(d,x): return int(np.count_nonzero(d[P:P+N]*d[P-1:P+N-1]!=x[:N]))

# ---- pilot-only features: this function only ever receives the P pilot observations ----
FEATURES=[f'corr{l}' for l in range(7)]+['log_linear_residual','power','kurtosis','T_log_res_first','T_log_res_second','T_free_errors',
  'N_log_mse_first','N_log_mse_second','N_known_errors','N_free_errors','N_margin_mean','N_margin_std','N_margin_p10']
_S=np.array([np.pad(PILOT,(l,0))[:P] for l in range(7)]).T[16:P]; _Sinv=np.linalg.pinv(_S)
def pilot_features(yp,m):
    assert len(yp)==P
    z=align(yp); a,b,mid=16,P-LAG,(16+P-LAG)//2; s=PILOT
    c=_S.T@z[16:]/len(_S); lin=np.mean((z[16:]-_S@(_Sinv@z[16:]))**2)
    pw=np.mean(abs(yp)**2); ku=np.mean(abs(yp)**4)/pw**2
    _,r=run_T(z,m); dT,_=run_T(z,m,16)
    _,q=run_N(z,m); dN,_=run_N(z,m,16)
    e=lambda v,i,j:np.log(np.mean(v[i:j]**2)+1e-6)
    g=(q*s)[a:b]
    return np.array([*c,np.log(lin+1e-6),pw,ku,e(r,a,mid),e(r,mid,b),np.mean(dT[a:b]!=s[a:b]),e(q-s,a,mid),e(q-s,mid,b),
                     np.mean(g<0),np.mean(dN[a:b]!=s[a:b]),g.mean(),g.std(),np.quantile(g,.1)])

# ---- manifests ----
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*a): return subprocess.run(['git',*a],cwd=REPO,capture_output=True,text=True).stdout.strip()
def manifest(stage,name,outputs,seeds,started,**extra):
    import scipy
    src=sorted(list((ROOT/'scripts').glob('*.py'))+list((ROOT/'scripts').glob('*.cpp')))+[ROOT/'config.json']
    v={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'gxx':subprocess.run(['g++','-dumpfullversion'],capture_output=True,text=True).stdout.strip(),'platform':platform.platform()}
    if 'torch' in sys.modules: v['torch']=sys.modules['torch'].__version__
    r={'run_id':f"m1_{stage}_{name}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",'stage':stage,'command':' '.join([Path(sys.argv[0]).name,*sys.argv[1:]]),
       'git_commit':git('rev-parse','HEAD'),'uncommitted_source_changes':bool(git('status','--porcelain','--',str(ROOT/'scripts'),str(ROOT/'config.json'))),
       'environment':v,'seeds':seeds,'seconds':round(time.time()-started,1),
       'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in src},'output_sha256':{str(Path(p).relative_to(ROOT)):sha(p) for p in outputs},**extra}
    (ROOT/'manifests'/f'{stage}_{name}.json').write_text(json.dumps(r,indent=1)+'\n')

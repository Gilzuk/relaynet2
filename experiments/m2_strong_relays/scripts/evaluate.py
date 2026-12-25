"""Paired two-hop evaluation.  python evaluate.py uncoded|coded SNR [dev|test] [BLOCKS]"""
from train import *
from multiprocessing import Pool
HARD=['L','V','N','T','W']                         # uncoded: the same receiver at the relay and at the destination
SOFT=['L_dec/L','N_dec/N','N_hard/N','N_hard/T3','V_hard/T3','T_hard/T3','N_dec/T3','T_dec/T3','T3_dec/T3','perfect/T3','W_dec/T3']
_M={}
def model(L,T,snr):
    if (L,T,snr) not in _M: _M[L,T,snr]=load2(L,T,snr)
    return _M[L,T,snr]
def hard(k,Z,m): return run_W(Z,m)[0] if k=='W' else np.array([run_N(z,m)[0] if k=='N' else rec_T(z,m)[0] if k=='T' else run_V(z,m,key=k)[0] for z in Z])
def two_hop(gs,L,T,snr,S):
    """channels and noise of both hops for the frames S"""
    q=[(draw_channel(g,L,T),draw_noise(g,snr),draw_channel(g,L,T),draw_noise(g,snr)) for g in gs]
    return np.array([align(transmit(s,c1,w1)) for s,(c1,w1,_,_) in zip(S,q)]),lambda D:np.array([align(transmit(d,c2,w2)) for d,(_,_,c2,w2) in zip(D,q)])
def job_uncoded(a):
    tag,i,snr,ids=a; L,T=FAMILIES[i]; m=model(L,T,snr); gs=[np.random.default_rng([tag,L,T,snr,b]) for b in ids]; q=[draw_bits(g) for g in gs]; X=[u for u,_ in q]
    Z,hop2=two_hop(gs,L,T,snr,[s for _,s in q]); out=np.zeros((len(ids),2,len(HARD)),int)
    for j,k in enumerate(HARD):
        D=hard(k,Z,m); E=hard(k,hop2(D),m); out[:,0,j]=[bit_errors(d,x) for d,x in zip(D,X)]; out[:,1,j]=[bit_errors(d,x) for d,x in zip(E,X)]
    return out
def turbo(lp,L,it,p):
    """Equalizer and decoder exchange extrinsic LLRs it times after the first pass. p: symbol error rate of the forwarding relay."""
    La=np.zeros(n-P)
    for r in range(it+1):
        post=eq_bcjr(lp,L,La); Lu,Le=decode(reliability(post[:N]-La[:N],p)); La[:N]=reliability(np.clip(Le,-40,40),p)
    return Lu,post
def soft_rx(kind,z,m,p,w=None):
    """info LLRs and tail decisions. kind: L or N (calibrated soft output, decoder BCJR), T0/T3 (trellis BCJR, 0/3 iterations), W0 (ViterbiNet scores)"""
    if kind in 'LN': q=raw_llr(kind,z,m)*m['soft_'+kind]; return decode(reliability(q[P:P+N],p))[0],q[P:]
    if kind[0]=='W': lp=w
    else: lp=-(z[P:,None]-rec_T(z,m)[1][P:])**2/(2*m['var'])
    return turbo(lp,m['L'],int(kind[1]),p)
def job_coded(a):
    tag,i,snr,ids,ps,sysn=a; L,T=FAMILIES[i]; m=model(L,T,snr); gs=[np.random.default_rng([tag,L,T,snr,b]) for b in ids]
    U=[g.integers(0,2,M-6) for g in gs]; S=np.array([frame_symbols(u,g) for u,g in zip(U,gs)]); Z,hop2=two_hop(gs,L,T,snr,S); relays=sorted({s.split('/')[0] for s in sysn}); D={}
    for r in relays:
        k=r.split('_')[0]
        if r=='perfect': D[r]=S
        elif r.endswith('hard'): D[r]=hard(k,Z,m)
        else:
            w=run_W(Z,m,record=True)[1] if k=='W' else [None]*len(Z); d=[]
            for z,v in zip(Z,w):
                Lu,t=soft_rx({'T':'T0','W':'W0'}.get(k,k),z,m,0.,v); d.append(np.r_[PILOT,(2.*encode((Lu>0).astype(int))-1)[PERM],np.where(t[N:]>0,1.,-1.)])
            D[r]=np.array(d)
    sym={r:(D[r][:,P:P+N]!=S[:,P:P+N]).sum(1) for r in relays}
    if ps is None: return sym
    Y={r:hop2(D[r]) for r in relays}; out=np.zeros((len(ids),len(sysn)),int)
    for j,s in enumerate(sysn):
        r,k=s.split('/')
        for b,(z,u) in enumerate(zip(Y[r],U)): out[b,j]=np.count_nonzero((soft_rx(k,z,m,ps[i][r])[0]>0)!=u)
    return out,sym
def chunks(B,q=25): return [range(i,min(i+q,B)) for i in range(0,B,q)]
if __name__=='__main__':
    t0=time.time(); mode,snr=sys.argv[1],int(sys.argv[2]); name=sys.argv[3] if len(sys.argv)>3 else 'test'; B=int(sys.argv[4]) if len(sys.argv)>4 else C2['test_blocks_per_family'][mode]
    q=range(len(FAMILIES)); f=ROOT2/'counts'/f'{mode}_{name}_snr{snr}.npz'
    with Pool(C2['workers']) as pool:
        if mode=='uncoded':
            tag=TAG2['test' if name=='test' else 'dev']; J=[(tag,i,snr,c) for c in chunks(B) for i in q]; o=pool.map(job_uncoded,J,chunksize=1)
            c=np.array([np.concatenate([v for a,v in zip(J,o) if a[1]==i]) for i in q]); np.savez_compressed(f,relay=c[:,:,0].astype('u2'),dest=c[:,:,1].astype('u2'),receivers=HARD,families=[fam(*x) for x in FAMILIES],bits=N)
            print(mode,name,snr,'relay',dict(zip(HARD,(c[:,:,0].mean((0,1))/N).round(6))),'dest',dict(zip(HARD,(c[:,:,1].mean((0,1))/N).round(6))))
        else:
            sysn=[s for s in SOFT if s[0]!='W' or snr==C2['snr_db_coded']['primary']]
            J=[(TAG2['cval'],i,snr,c,None,sysn) for i in q for c in chunks(C2['coded_validation_blocks'])]; o=pool.map(job_coded,J,chunksize=1)
            ps=[{r:float(np.mean(np.concatenate([v[r] for a,v in zip(J,o) if a[1]==i])))/N for r in o[0]} for i in q]
            tag=TAG2['ctest'] if name=='test' else TAG2['dev']; J=[(tag,i,snr,c,ps,sysn) for c in chunks(B) for i in q]; o=pool.map(job_coded,J,chunksize=1)
            c=np.array([np.concatenate([v[0] for a,v in zip(J,o) if a[1]==i]) for i in q]); rel=list(o[0][1]); y=np.array([np.stack([np.concatenate([v[1][r] for a,v in zip(J,o) if a[1]==i]) for r in rel],1) for i in q])
            np.savez_compressed(f,dest=c.astype('u2'),relay_symbol_errors=y.astype('u2'),systems=sysn,relays=rel,p_relay=[[d[r] for r in rel] for d in ps],families=[fam(*x) for x in FAMILIES],bits=M-6)
            for j,s in enumerate(sysn): print(mode,name,snr,s.ljust(12),'BER %.6f  block failures %.4f'%(c[:,:,j].mean()/(M-6),(c[:,:,j]>0).mean()))
    print('seconds',round(time.time()-t0),flush=True)

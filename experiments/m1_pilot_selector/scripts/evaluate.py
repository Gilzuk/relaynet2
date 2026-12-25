"""Paired two-hop evaluation and pilot features.  python evaluate.py SET SNR FIT   (SET: seltrain, selval, test, dev)
Writes counts/SET_snrS_fitF.npz and features/SET_snrS_fitF.npz, both keyed by (family index, block index)."""
from common import *
from multiprocessing import Pool
def second_hop(d,x,ch,w,m):
    """Relay sends the known pilots and then its own decisions; the destination runs both receivers."""
    t=d.copy(); assert (t[:P]==PILOT).all()
    y=transmit(t,ch,w); z=align(y)
    return y,[bit_errors(RX[k](z,m)[0],x) for k in 'TN']
def frame(m,c1,c2,g,snr,want_features):
    x,s=draw_bits(g); w1=draw_noise(g,snr); w2=draw_noise(g,snr)
    y=transmit(s,c1,w1); z=align(y); rel=[];dst=[];ys=[]
    for k in 'TN':
        d=RX[k](z,m)[0]; rel.append(bit_errors(d,x)); y2,e=second_hop(d,x,c2,w2,m); dst+=e; ys.append(y2)
    f=None
    if want_features:
        assert np.array_equal(ys[0][:P],ys[1][:P])   # hop-2 pilots do not depend on the relay receiver
        f=np.r_[pilot_features(y[:P],m),pilot_features(ys[0][:P],m)]
    return rel,dst,f
_M={}
def job(a):
    name,snr,fit,i,b,reps=a; L,T=FAMILIES[i]; key=(L,T,fit)
    if key not in _M: _M[key]=load(L,T,fit)
    m=_M[key]; g=np.random.default_rng([TAG[name],snr,L,T,b])   # independent of the fit: fits are paired on blocks
    c1=draw_channel(g,L,T); c2=draw_channel(g,L,T)
    rel,dst,f=frame(m,c1,c2,g,snr,True); r=np.zeros(4,int)
    for k in range(reps): r+=frame(m,c1,c2,np.random.default_rng([TAG['replicate'],TAG[name],snr,L,T,b,k]),snr,False)[1]
    return rel+dst+list(r),f
def run(name,snr,fit,B,reps):
    ids=[(i,b) for i in range(len(FAMILIES)) for b in range(B)]
    with Pool(CFG['workers']) as pool: out=pool.map(job,[(name,snr,fit,i,b,reps) for i,b in ids],chunksize=50)
    c=np.array([o[0] for o in out],dtype=np.uint16); f=np.array([o[1] for o in out],dtype=np.float32)
    assert np.isfinite(f).all()
    return np.array(ids,dtype=np.uint16),c,f
if __name__=='__main__':
    t0=time.time(); name,snr,fit=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
    B=CFG['blocks_per_family'].get(name,400); reps=int(os.environ.get('REPLICATES',CFG['replicates_for_channel_oracle'])) if name in('test','dev') else 0
    ids,c,f=run(name,snr,fit,B,reps); tag=f'{name}_snr{snr}_fit{fit}'
    pc,pf=ROOT/'counts'/f'{tag}.npz',ROOT/'features'/f'{tag}.npz'
    common=dict(family=ids[:,0],block=ids[:,1],families=[fam(*q) for q in FAMILIES])
    np.savez_compressed(pc,**common,relay_errors=c[:,:2],dest_errors=c[:,2:6],oracle_choice=c[:,2:6].argmin(1).astype('uint8'),oracle_errors=c[:,2:6].min(1),
        replicate_dest_errors=c[:,6:10],replicates=reps,scored_bits=N,scored_bits_total=N*len(c),combos=COMBOS,relay_receivers=['T','N'])
    np.savez_compressed(pf,**common,features=f,names=[f'{h}_{k}' for h in('hop1','hop2') for k in FEATURES])
    manifest('blocks',tag,[pc,pf],{'tag':TAG[name],'replicate':TAG['replicate'],'snr':snr,'blocks_per_family':B,'fit':fit},t0)
    print(tag,'BER',dict(zip(COMBOS,(c[:,2:6].mean(0)/N).round(6))),'oracle',round(c[:,2:6].min(1).mean()/N,6),round(time.time()-t0),'s',flush=True)

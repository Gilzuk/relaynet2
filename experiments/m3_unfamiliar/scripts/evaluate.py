"""Paired two-hop test, same receiver at both nodes.  python evaluate.py SNR [dev|test] [BLOCKS] [BLOCKS_W]"""
from prepare import *
import pickle
RX=['L_broad','N_broad','N_narrow','T_broad','T_narrow','lmmse','rapp','mixture','neural','genie','W_broad']
def run(k,Z,true,P,snr,K):
    c=K['ch'][P]; v=var(snr)
    if k=='genie': return np.array([kalman(z,P,m,np.eye(S),v,0.,P,1)[0] for z,m in zip(Z,true)])
    if k in EST: (fa,q),_=c[k]; m,C=start(k,Z,P,K['pr'][P],v); return np.array([kalman(z,P,m[i],C[i],fa*v,q,P)[0] for i,z in enumerate(Z)])
    r={**K['fx'][('T' if k[0]=='L' else k[0])+k[1:]],'L':L}; s=c[k][0]
    if k[0]=='W': return B2.run_W(Z,r,s)[0]
    return np.array([B2.run_V(z,r,s,'L')[0] if k[0]=='L' else net_dfe(z,r,s,P) if k[0]=='N' else B2.rec_T(z,r,s)[0] for z in Z])
_K={}
def job(a):
    tag,cell,P,snr,b,withW=a
    if snr not in _K: _K[snr]=pickle.load(open(ROOT3/'checkpoints'/f'snr{snr}.pkl','rb'))
    set_pilot(P); K=_K[snr]; k=50; g=np.random.default_rng([tag,CELLS.index(cell),P,snr,b]); x,s=symbols(g,k,P); H=[(*draw(g,cell,k),g.uniform(0,2*np.pi,k),noise(g,k,s.shape[1],snr)) for _ in range(2)]
    def hop(s,q): h,f,ph,w=q; Z,r=align(send(s,h,f,ph,w),P); return Z,table(h,f,ph,r)
    Z,t=hop(s,H[0]); o=np.full((k,2,len(RX),2),65535)
    for j,r in enumerate(RX):
        if r[0]=='W' and not withW: continue
        D=run(r,Z,t,P,snr,K); o[:,0,j]=errors(D,x,P); o[:,1,j]=errors(run(r,*hop(D,H[1]),P,snr,K),x,P)
    return o
if __name__=='__main__':
    t0=time.time(); snr=int(sys.argv[1]); name=sys.argv[2] if len(sys.argv)>2 else 'test'; B=int(sys.argv[3]) if len(sys.argv)>3 else C3['test_blocks']; BW=int(sys.argv[4]) if len(sys.argv)>4 else C3['test_blocks_viterbinet']
    J_=[(TAG3[name],c,P,snr,b,b*50<BW) for b in range(B//50) for c in CELLS for P in PILOTS]
    with Pool(C3['workers']) as p: o=p.map(job,J_,chunksize=1)
    c=np.array([[np.concatenate([v for a,v in zip(J_,o) if a[1]==cell and a[2]==P]) for P in PILOTS] for cell in CELLS])     # cell, pilots, block, node, receiver, (all, first 200)
    np.savez_compressed(ROOT3/'counts'/f'{name}_snr{snr}.npz',errors=c.astype('u2'),cells=CELLS,pilots=PILOTS,receivers=RX,nodes=['relay','destination'],windows=[N,NS])
    d=np.where(c==65535,np.nan,c)
    for i,cell in enumerate(CELLS):
        for j,P in enumerate(PILOTS): print(cell.ljust(9),str(P).rjust(3),' '.join(f'{r} {x:.4f}|{y:.4f}' for r,x,y in zip(RX,np.nanmean(d[i,j,:,1,:,0],0)/N,np.nanmean(d[i,j,:,1,:,1],0)/NS)))
    print('seconds',round(time.time()-t0))

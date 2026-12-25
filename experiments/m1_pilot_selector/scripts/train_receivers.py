"""Train one trellis table and one neural DFE per channel family on identical examples.
python train_receivers.py FIT [FIT ...]"""
from common import *
from multiprocessing import Pool
R=CFG['receiver_training']
def examples(L,T,fit):
    """Teacher-forced examples from frames built exactly like the test frames (pilot phase estimate included)."""
    Z=[];S=[]
    for i,snr in enumerate(R['snr_db']):
        for b in range(R['blocks_per_snr']):
            g=np.random.default_rng([TAG['rxtrain'],fit,L,T,snr,b])
            ch=draw_channel(g,L,T); _,s=draw_bits(g); Z.append(align(transmit(s,ch,draw_noise(g,snr)))); S.append(s)
    k=np.arange(P,P+N)
    X=np.concatenate([np.c_[np.stack([z[k+r] for r in range(-5,6)],1),np.stack([s[k-l] for l in range(1,L)],1)] for z,s in zip(Z,S)])
    Y=np.concatenate([s[k] for s in S])
    return X,Y
def train_trellis(X,Y,L):
    bits=np.c_[Y,X[:,11:]]>0; j=(bits*(1<<np.arange(L))).sum(1); z=X[:,5]; M=(1<<L)-1
    c=np.bincount(j,minlength=M+1); t=np.bincount(j,z,M+1); assert (c>0).all()
    rev=M-np.arange(M+1); mu=(t-t[rev])/(c+c[rev])
    return mu,c,float(np.mean((z-mu[j])**2))
def train_ndfe(X,Y,seed):
    D=X.shape[1]; X=X.astype('f'); Y=Y.astype('f')[:,None]; g=np.random.default_rng(seed)
    w=np.concatenate([g.uniform(-1/np.sqrt(f),1/np.sqrt(f),f*h) for f,h in [(D,H),(H,1)]]).astype('f')
    U=w[:D*H].reshape(D,H); V=w[D*H:].reshape(H,1); m=np.zeros_like(w); v=m.copy(); step=0; loss=[]
    for epoch in range(R['epochs']):
        order=g.permutation(len(Y)); tot=0.
        for i in range(0,len(order),R['batch']):
            ix=order[i:i+R['batch']]; a=X[ix]; b=Y[ix]
            h=np.tanh(a@U); p=np.tanh(h@V); tot+=float(((p-b)**2).sum())
            d=2/len(ix)*(p-b)*(1-p*p)
            grad=np.concatenate([(a.T@((d@V.T)*(1-h*h))).ravel(),(h.T@d).ravel()]); step+=1
            m=.9*m+.1*grad; v=.999*v+.001*grad**2
            w-=R['lr']*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        loss.append(tot/len(Y))
    return U.copy(),V.ravel().copy(),step,loss
def job(a):
    L,T,fit=a; t0=time.time(); X,Y=examples(L,T,fit)
    mu,c,var=train_trellis(X,Y,L); U,V,steps,loss=train_ndfe(X,Y,[TAG['rxinit'],fit,L,T])
    m={'L':L,'mu':mu,'U':np.ascontiguousarray(U,float),'V':np.ascontiguousarray(V,float)}
    # adaptation step per receiver: single-hop BER on separate validation blocks at the primary SNR
    grid=CFG['step_grid']; err=np.zeros((2,len(grid)),int); B=CFG['step_validation_blocks']
    for b in range(B):
        g=np.random.default_rng([TAG['rxval'],fit,L,T,b]); ch=draw_channel(g,L,T); x,s=draw_bits(g)
        z=align(transmit(s,ch,draw_noise(g,CFG['snr_db_primary'])))
        for i,f in enumerate((run_T,run_N)):
            for j,st in enumerate(grid): err[i,j]+=bit_errors(f(z,m,step=st)[0],x)
    sT,sN=(grid[int(np.argmin(e))] for e in err)
    pT,pN=(ROOT/'checkpoints'/f'{k}_{fam(L,T)}_fit{fit}.npz' for k in ('trellis','ndfe'))
    np.savez(pT,mu=mu,step=sT,counts=c,L=L,T=T); np.savez(pN,U=U,V=V,step=sN,L=L,T=T)
    return dict(family=fam(L,T),fit=fit,examples=len(Y),trellis_states=1<<(L-1),table_entries=len(mu),min_entry_count=int(c.min()),table_residual_var=var,
      ndfe_inputs=U.shape[0],ndfe_weights=U.size+V.size,adam_steps=steps,loss_first=loss[0],loss_last=loss[-1],step_T=sT,step_N=sN,
      val_ber_T=err[0].min()/(B*N),val_ber_N=err[1].min()/(B*N),
      **{f'val_T_{g}':err[0,j]/(B*N) for j,g in enumerate(grid)},**{f'val_N_{g}':err[1,j]/(B*N) for j,g in enumerate(grid)},seconds=round(time.time()-t0,1)),loss
if __name__=='__main__':
    import csv
    t0=time.time(); build()
    for fit in map(int,sys.argv[1:]):
        with Pool(CFG['workers']) as pool: out=pool.map(job,[(L,T,fit) for L,T in FAMILIES],chunksize=1)
        rows=[r for r,_ in out]
        # validation: dimensions, finiteness, budget
        for (L,T),r in zip(FAMILIES,rows):
            m=load(L,T,fit); D=10+L
            assert m['mu'].shape==(1<<L,) and m['U'].shape==(D,H) and m['V'].shape==(H,)
            assert all(np.isfinite(m[k]).all() for k in ('mu','U','V')) and np.allclose(m['mu'],-m['mu'][::-1])
            assert r['adam_steps']==R['adam_steps'] and r['examples']==R['examples']
        with open(ROOT/'results'/f'receiver_training_fit{fit}.csv','w',newline='') as f:
            w=csv.DictWriter(f,rows[0]); w.writeheader(); w.writerows(rows)
        with open(ROOT/'logs'/f'train_loss_fit{fit}.csv','w',newline='') as f:
            w=csv.writer(f); w.writerow(['family']+[f'epoch{e+1}' for e in range(R['epochs'])]); w.writerows([[r['family'],*(f'{v:.6f}' for v in l)] for r,l in out])
        files=[ROOT/'checkpoints'/f'{k}_{fam(L,T)}_fit{fit}.npz' for k in ('trellis','ndfe') for L,T in FAMILIES]
        manifest('receivers',f'fit{fit}',files,{k:TAG[k] for k in ('pilot','rxtrain','rxinit','rxval')}|{'fit':fit},t0,checks='dimensions, finiteness, antisymmetry, examples and Adam steps all passed')
        for r in rows: print(r['fit'],r['family'],'T %.5f (step %g)  N %.5f (step %g)'%(r['val_ber_T'],r['step_T'],r['val_ber_N'],r['step_N']),r['seconds'],flush=True)

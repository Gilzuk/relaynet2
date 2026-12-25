"""Train LS DFE, Volterra DFE, neural DFE, trellis table and ViterbiNet on the same frames, and pick
each receiver's settings on the same separate validation frames.  python train.py SNR [SNR ...]"""
from base import *
from train_receivers import train_trellis,train_ndfe
R=C2['receiver_training']
def frames(L,T,snr,tag,ids):
    Z=[];S=[];X=[]
    for b in ids:
        g=np.random.default_rng([tag,L,T,snr,b]); ch=draw_channel(g,L,T); x,s=draw_bits(g); Z.append(align(transmit(s,ch,draw_noise(g,snr)))); S.append(s); X.append(x)
    return np.array(Z),np.array(S),np.array(X)
def inputs(Z,S,L):
    k=np.arange(P,P+N); X=np.concatenate([np.c_[np.stack([z[k+r] for r in range(-5,6)],1),np.stack([s[k-l] for l in range(1,L)],1)] for z,s in zip(Z,S)]); return X,S[:,k].ravel()
def fit_ls(X,Y,idn):
    F=np.c_[X,X[:,idn].prod(2)] if len(idn) else X; A=F.T@F; return np.linalg.solve(A+1e-6*np.trace(A)/len(A)*np.eye(len(A)),F.T@Y)
def train_vn(X,Y,L,seed):
    q=C2['viterbinet']; g=torch.Generator().manual_seed(seed); th=[t.requires_grad_(True) for t in vn_init(L,g)]; opt=torch.optim.Adam(th,lr=q['lr'])
    j=((np.c_[Y,X[:,11:]]>0)*(1<<np.arange(L))).sum(1); z=torch.tensor(X[:,5],dtype=torch.float32); y=torch.tensor(j); loss=[]
    for e in range(q['epochs']):
        o=torch.randperm(len(y),generator=g); tot=0.
        for i in range(0,len(o),q['batch']):
            ix=o[i:i+q['batch']]; l=torch.nn.functional.cross_entropy(vn_logits([t[None] for t in th],z[ix][None])[0],y[ix]); opt.zero_grad(); l.backward(); opt.step(); tot+=float(l.detach())*len(ix)
        loss.append(tot/len(y))
    return [t.detach().numpy() for t in th],loss
errs=lambda D,X:sum(bit_errors(d,x) for d,x in zip(D,X))
def path(L,T,snr): return ROOT2/'checkpoints'/f'{fam(L,T)}_snr{snr}.npz'
def load2(L,T,snr):
    q=np.load(path(L,T,snr)); m={k:(q[k].item() if q[k].ndim==0 else q[k]) for k in q.files}; m['W']=[m.pop(f'W{i}') for i in range(6)]; return m
def job(a):
    L,T,snr=a; t0=time.time(); fi=FAMILIES.index((L,T)); m=dict(L=L); q=R['blocks']//3; one=frames(L,T,snr,TAG2['train'],range(R['blocks']))
    mix=[frames(L,T,s,TAG2['train'],range(1000+i*q,1000+(i+1)*q)) for i,s in enumerate(R['mixture_db'])]
    data=dict(one=inputs(*one[:2],L),mix=inputs(np.concatenate([v[0] for v in mix]),np.concatenate([v[1] for v in mix]),L)); X,Y=data['one']
    j=((np.c_[Y,X[:,11:]]>0)*(1<<np.arange(L))).sum(1); R0=C2['viterbinet_replay_store']; m['rz'],m['ry']=X[:R0,5],j[:R0]
    m['mu'],_,m['var']=train_trellis(X,Y,L); m['W'],loss=train_vn(X,Y,L,TAG2['init']*1000+snr*20+fi)
    Zv,Sv,Xv=frames(L,T,snr,TAG2['val'],range(C2['validation_blocks'])); tot=N*len(Zv); row=dict(family=fam(L,T),snr=snr); r={}; dfe=[]
    def search(k,cands,run):
        """cands: (label, parameters). Every candidate is tried with every step; the lowest validation BER is kept."""
        out=[]
        for lab,pa in cands:
            e=[errs([run(z,{**m,**pa},s)[0] for z in Zv],Xv) for s in GRID]; i=int(np.argmin(e)); out.append((e[i],GRID[i],lab,pa)); row[f'val_{k}_{lab}']=e[i]/tot
        e,s,lab,pa=min(out,key=lambda o:o[0]); m.update(pa); m['step_'+k]=s; r[k]=e; row['choice_'+k]=lab
    search('L',[(d,dict(w_L=fit_ls(*data[d],[]),id_L=np.zeros((0,3),np.int32))) for d in data],lambda z,q,s:run_V(z,q,s,'L'))
    search('V',[(f'{d}_c{c}f{fb}',dict(id_V=(i:=monomials(L,c,fb)),w_V=fit_ls(*data[d],i))) for d in data for c,fb in C2['volterra_candidates']],lambda z,q,s:run_V(z,q,s))
    def net(d,i): U,V,_,_=train_ndfe(*data[d],[TAG2['init'],snr,L,T,i]); return dict(U=np.ascontiguousarray(U,float),V=np.ascontiguousarray(V,float))
    search('N',[(f'{d}_init{i}',net(d,i)) for d in data for i in range(R['network_restarts'])],lambda z,q,s:run_N(z,q,step=s))
    search('T',[('one',{})],lambda z,q,s:rec_T(z,q,s)); t2=time.time()
    use=MODES if snr in C2['viterbinet_snrs'] else MODES[:1]; B=25; ew=[sum(errs(run_W(Zv[i:i+B],m,q)[0],Xv[i:i+B]) for i in range(0,len(Zv),B)) for q in use]
    i=int(np.argmin(ew)); m['mode_W']=use[i]; r['W']=ew[i]
    w=m.pop('W'); np.savez(path(L,T,snr),**m,**{f'W{i}':t for i,t in enumerate(w)})
    row={**{k:row.pop(k) for k in ('family','snr')},**{f'val_ber_{k}':r[k]/tot for k in 'LVNTW'},'val_ber_W_frozen':ew[0]/tot,**{f'step_{k}':m['step_'+k] for k in 'LVNT'},'lr_W':m['mode_W'][0],'replay_W':m['mode_W'][1],
      **row,'weights_L':len(m['w_L']),'weights_V':len(m['w_V']),'weights_N':m['U'].size+m['V'].size,'entries_T':len(m['mu']),'weights_W':sum(t.size for t in w),'vn_loss_first':loss[0],'vn_loss_last':loss[-1],'seconds_other':round(t2-t0,1),'seconds_W':round(time.time()-t2,1)}
    return row
if __name__=='__main__':
    import csv; from multiprocessing import Pool
    build()
    for snr in map(int,sys.argv[1:]):
        with Pool(C2['workers']) as pool: rows=pool.map(job,[(L,T,snr) for L,T in FAMILIES[::-1]],chunksize=1)[::-1]
        with open(ROOT2/'results'/f'receiver_training_snr{snr}.csv','w',newline='') as f: w=csv.DictWriter(f,rows[0]); w.writeheader(); w.writerows(rows)
        for r in rows: print(snr,r['family'],' '.join(f"{k} {r['val_ber_'+k]:.5f}" for k in 'LVNTW'),'frozen W %.5f'%r['val_ber_W_frozen'],'|',r['choice_L'],r['choice_V'],r['choice_N'],(r['lr_W'],r['replay_W']),'s',r['seconds_other'],r['seconds_W'],flush=True)

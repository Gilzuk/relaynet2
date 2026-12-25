"""Train every receiver, on the paper's five-tap static family (narrow) or on the broad set, and pick settings on broad validation frames.
python prepare.py SNR"""
from m3 import *
from multiprocessing import Pool
def dataset(cell,snr):
    """Teacher-forced examples: 100 payload symbols from each of 1,620 channels, phase corrected with 50 pilots."""
    k,ns,P=C3['train_channels'],C3['symbols_per_channel'],TRAINP; g=np.random.default_rng([TAG3['train'],CELLS.index(cell),snr]); h,f=draw(g,cell,k); s=np.c_[np.tile(PIL[P],(k,1)),g.choice([-1.,1.],(k,ns+5))]
    z,_=align(send(s,h,f,g.uniform(0,2*np.pi,k),noise(g,k,s.shape[1],snr)),P); i=np.arange(P,P+ns)
    return np.concatenate([np.stack([z[:,i+r] for r in range(-5,6)],2),np.stack([s[:,i-l] for l in range(1,L)],2)],2).reshape(-1,10+L),s[:,i].ravel()
def frames(tag,cell,P,snr,k,b=0):
    g=np.random.default_rng([tag,CELLS.index(cell),P,snr,b]); x,s=symbols(g,k,P); h,f=draw(g,cell,k); ph=g.uniform(0,2*np.pi,k); Z,r=align(send(s,h,f,ph,noise(g,k,s.shape[1],snr)),P); return Z,x,table(h,f,ph,r)
def fixed(a):
    """receivers with trained weights: L, N, T table, W"""
    kind,cell,snr,i=a; X,Y=dataset(cell,snr); seed=[TAG3['init'],CELLS.index(cell),snr,i]
    if kind=='N': U,V,_,_=T2.train_ndfe(X,Y,seed); return dict(U=np.ascontiguousarray(U,float),V=np.ascontiguousarray(V,float))
    if kind=='W':
        w,_=T2.train_vn(X,Y,L,int(np.random.default_rng(seed).integers(1<<30))); j=((np.c_[Y,X[:,11:]]>0)*(1<<np.arange(L))).sum(1); o=np.random.default_rng(seed).permutation(len(Y))[:B2.C2['viterbinet_replay_store']]; return dict(W=w,rz=X[o,5],ry=j[o])
    mu,_,v=T2.train_trellis(X,Y,L); return dict(mu=mu,var=v,w_L=T2.fit_ls(X,Y,[]),id_L=np.zeros((0,3),np.int32))
def prior(a):
    """What the table estimators know before a frame: moments and stored tables of the broad set, and the neural estimator trained on it."""
    P,snr=a; torch.set_num_threads(1); v=var(snr); g=np.random.default_rng([TAG3['prior'],P,snr]); _,mu=sample_pilot(g,C3['prior_samples'],P,snr); pr=dict(mu=mu,m=mu.mean(0),C=np.cov(mu.T)+1e-6*np.eye(S))
    # taps and log A of the same set, for the Rapp fit; the phase error scales both by its cosine
    h,_=draw(g,'covered',20000); A=np.exp(g.uniform(np.log(.8),np.log(3),20000)); th=np.c_[h,np.log(A)]; pr['th']=th.mean(0); pr['Ti']=np.linalg.inv(np.cov(th.T)+1e-4*np.eye(L+1))
    q=C3['estimator_net']; torch.manual_seed(TAG3['init']+P*100+snr); net=torch.nn.Sequential(torch.nn.Linear(2*S,128),torch.nn.Tanh(),torch.nn.Linear(128,128),torch.nn.Tanh(),torch.nn.Linear(128,S)); torch.nn.init.zeros_(net[4].weight)
    opt=torch.optim.Adam(net.parameters(),lr=q['lr']); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,q['steps']); loss=[]
    for t in range(q['steps']):
        Z,m=sample_pilot(g,q['batch'],P,snr); x,m0=net_input(Z,P,pr,v); l=((net(torch.tensor(x,dtype=torch.float32))-torch.tensor(m-m0,dtype=torch.float32))**2).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step(); loss.append(l.item())
    pr['net']=[(net[i].weight.detach().numpy().astype(float),net[i].bias.detach().numpy().astype(float)) for i in (0,2,4)]
    Z,m=sample_pilot(np.random.default_rng([TAG3['calib'],P,snr]),20000,P,snr); x,m0=net_input(Z,P,pr,v); e=m0+net_apply(pr['net'],x)-m; pr['netC']=np.cov(e.T)+1e-6*np.eye(S); pr['mse']=dict(lmmse=float(((m0-m)**2).mean()),neural=float((e**2).mean())); return pr
def tune(a):
    """online settings per pilot length on 300 broad validation frames"""
    P,snr,fx,pr=a; set_pilot(P); Z,X,_=frames(TAG3['val'],'covered',P,snr,C3['validation_frames']); v=var(snr); ch={}; log=[]
    score=lambda run:sum(errors(np.array([run(z)]),X[[i]],P)[0,0] for i,z in enumerate(Z))
    for name,r in fx.items():
        kinds={'L':lambda z,s,r=r:B2.run_V(z,{**r,'L':L},s,'L')[0],'T':lambda z,s,r=r:B2.rec_T(z,{**r,'L':L},s)[0]} if name[0]=='T' else {'N':lambda z,s,r=r:net_dfe(z,{**r,'L':L},s,P)} if name[0]=='N' else {}
        for k,f in kinds.items():
            e=[score(lambda z:f(z,s)) for s in C3['step_grid']]; ch[k+name[1:]]=(C3['step_grid'][int(np.argmin(e))],min(e)/(N*len(Z)))
        if name[0]=='W':
            e=[sum(errors(B2.run_W(Z[i:i+25],{**r,'L':L},q)[0],X[i:i+25],P)[:,0].sum() for i in range(0,len(Z),25)) for q in C3['viterbinet_modes']]; ch[name]=(C3['viterbinet_modes'][int(np.argmin(e))],min(e)/(N*len(Z)))
    for kind in EST:
        m,C=start(kind,Z,P,pr,v); o=[]
        for fa in C3['kalman_grid']['noise_factor']:
            for q in C3['kalman_grid']['drift']: o.append((sum(errors(np.array([kalman(z,P,m[i],C[i],fa*v,q,P)[0]]),X[[i]],P)[0,0] for i,z in enumerate(Z))/(N*len(Z)),fa,q))
        b=min(o); ch[kind]=((b[1],b[2]),b[0])
    return ch
if __name__=='__main__':
    import pickle; t0=time.time(); build(); snr=int(sys.argv[1])
    if 'tune' in sys.argv:      # settings only, for trained receivers
        K=pickle.load(open(ROOT3/'checkpoints'/f'snr{snr}.pkl','rb')); fx,pr=K['fx'],K['pr']
        with Pool(C3['workers']) as p: ch=dict(zip(PILOTS,p.map(tune,[(P,snr,fx,pr[P]) for P in PILOTS],chunksize=1)))
    else:
     with Pool(C3['workers']) as p:
        jobs=[(k,c,snr,i) for c in ('covered','familiar') for k,r in (('W',1),('N',C3['network_restarts']),('T',1)) for i in range(r) if not (k=='W' and c=='familiar')]
        a=p.map_async(prior,[(P,snr) for P in PILOTS],chunksize=1); o=p.map(fixed,jobs,chunksize=1); pr=dict(zip(PILOTS,a.get()))
        print('trained',round(time.time()-t0),{P:pr[P]['mse'] for P in PILOTS},flush=True)
        # the best of the network's starts on broad (or, for the narrow one, on familiar) validation frames without adaptation
        fx={}; set_pilot(TRAINP)
        for c,tagc in (('covered','_broad'),('familiar','_narrow')):
            Z,X,_=frames(TAG3['val'],c,TRAINP,snr,C3['validation_frames'],1)
            for (k,cc,_,i),r in zip(jobs,o):
                if cc!=c: continue
                if k=='N':
                    e=min(sum(errors(np.array([net_dfe(z,{**r,'L':L},s,TRAINP)]),X[[q]],TRAINP)[0,0] for q,z in enumerate(Z)) for s in (0.,.02,.16))
                    if 'N'+tagc not in fx or e<fx['N'+tagc]['e']: fx['N'+tagc]={**r,'e':e}
                else: fx[k+tagc]=r
        ch=dict(zip(PILOTS,p.map(tune,[(P,snr,fx,pr[P]) for P in PILOTS],chunksize=1)))
    pickle.dump(dict(fx=fx,pr=pr,ch=ch),open(ROOT3/'checkpoints'/f'snr{snr}.pkl','wb'))
    json.dump({str(P):dict(mse=pr[P]['mse'],settings={k:dict(setting=v[0],validation_ber=v[1]) for k,v in ch[P].items()}) for P in PILOTS},open(ROOT3/'results'/f'preparation_snr{snr}.json','w'),indent=1)
    for P in PILOTS: print(P,{k:(v[0],round(v[1],5)) for k,v in ch[P].items()})
    print('seconds',round(time.time()-t0))

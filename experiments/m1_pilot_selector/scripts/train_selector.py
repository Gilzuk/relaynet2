"""Train pilot-only selectors by direct minimisation of expected end-to-end bit errors.  python train_selector.py SNR FIT"""
from common import *
import torch
torch.set_num_threads(1)
CAND=[(0,0.),(0,1e-3),(16,0.),(16,1e-3),(64,0.),(64,1e-3)]   # hidden units (0 = linear), weight decay
KINDS={'joint':'pilot features of both hops, one four-way choice (primary)','local':'relay chooses from hop-1 pilots, destination from hop-2 pilots','joint_family':'as joint, plus the family label'}
def data(name,snr,fit):
    c=np.load(ROOT/'counts'/f'{name}_snr{snr}_fit{fit}.npz'); f=np.load(ROOT/'features'/f'{name}_snr{snr}_fit{fit}.npz')
    assert np.array_equal(c['family'],f['family']) and np.array_equal(c['block'],f['block'])
    return f['features'].astype(np.float64),c['dest_errors'].astype(np.float64),c['family'].astype(int)
def inputs(F,fam_,kind,mean,std):
    X=np.clip((F-mean)/std,-8,8)
    if kind=='joint_family': X=np.c_[X,np.eye(len(FAMILIES))[fam_]]
    return X.astype('f')
class Net(torch.nn.Module):
    def __init__(s,D,h,kind):
        super().__init__(); s.kind=kind
        mk=lambda d,o: torch.nn.Linear(d,o) if h==0 else torch.nn.Sequential(torch.nn.Linear(d,h),torch.nn.Tanh(),torch.nn.Linear(h,o))
        if kind=='local': s.r,s.d=mk(D//2,2),mk(D//2,2)
        else: s.f=mk(D,4)
    def forward(s,x):
        if s.kind!='local': return s.f(x)
        a,b=x.chunk(2,1); r,d=s.r(a),s.d(b)
        return (r[:,:,None]+d[:,None,:]).flatten(1)   # order TT, TN, NT, NN
def fit_one(X,E,Xv,Ev,kind,h,wd,seed,epochs=60):
    torch.manual_seed(seed); net=Net(X.shape[1],h,kind); opt=torch.optim.Adam(net.parameters(),2e-3,weight_decay=wd)
    X,E,Xv,Ev=[torch.tensor(a,dtype=torch.float32) for a in (X,E,Xv,Ev)]; scale=E.mean(); best=(np.inf,)
    for ep in range(epochs):
        for ix in torch.randperm(len(X)).split(512):
            opt.zero_grad(); loss=((net(X[ix]).softmax(1)*E[ix]).sum(1)/scale).mean(); loss.backward(); opt.step()
        with torch.no_grad(): v=float(Ev.gather(1,net(Xv).argmax(1,keepdim=True)).mean())/N
        if v<best[0]: best=(v,ep+1,{k:t.clone() for k,t in net.state_dict().items()})
    net.load_state_dict(best[2]); return net,best[0],best[1]
def choose(ck,F,fam_):
    net=Net(int(ck['D']),int(ck['hidden']),str(ck['kind'])); net.load_state_dict({k[2:]:torch.tensor(ck[k]) for k in ck.files if k.startswith('w_')})
    with torch.no_grad(): return net(torch.tensor(inputs(F,fam_,str(ck['kind']),ck['mean'],ck['std']))).argmax(1).numpy()
if __name__=='__main__':
    import csv
    t0=time.time(); snr,fit=int(sys.argv[1]),int(sys.argv[2]); tr,va=(sys.argv[3:5] if len(sys.argv)>3 else ('seltrain','selval'))
    F,E,A=data(tr,snr,fit); Fv,Ev,Av=data(va,snr,fit); mean,std=F.mean(0),F.std(0)+1e-9; rows=[]; files=[]
    allE,allA=np.r_[E,Ev],np.r_[A,Av]
    fixed=int(allE.mean(0).argmin()); per=np.array([allE[allA==i].mean(0).argmin() for i in range(len(FAMILIES))])
    for kind in KINDS:
        X,Xv=inputs(F,A,kind,mean,std),inputs(Fv,Av,kind,mean,std); best=None
        for j,(h,wd) in enumerate(CAND):
            net,v,ep=fit_one(X,E,Xv,Ev,kind,h,wd,TAG['selinit']+1000*fit+10*snr+j)
            rows.append(dict(snr=snr,fit=fit,kind=kind,hidden=h,weight_decay=wd,best_epoch=ep,val_ber=v,val_ber_best_fixed=Ev[:,fixed].mean()/N,val_ber_oracle=Ev.min(1).mean()/N))
            if best is None or v<best[1]: best=(net,v,h,j)
        p=ROOT/'checkpoints'/f'selector_{kind}_snr{snr}_fit{fit}.npz'
        np.savez(p,kind=kind,hidden=best[2],D=X.shape[1],mean=mean,std=std,candidate=best[3],best_fixed=fixed,best_fixed_per_family=per,**{'w_'+k:v.numpy() for k,v in best[0].state_dict().items()}); files.append(p)
    q=ROOT/'results'/f'selector_training_snr{snr}_fit{fit}.csv'
    with open(q,'w',newline='') as f: w=csv.DictWriter(f,rows[0]); w.writeheader(); w.writerows(rows)
    manifest('selector',f'snr{snr}_fit{fit}',files+[q],{'selinit':TAG['selinit'],'train_set':tr,'validation_set':va},t0)
    print(snr,fit,'fixed',COMBOS[fixed],'per family',[COMBOS[i] for i in per],{k:min(r['val_ber'] for r in rows if r['kind']==k) for k in KINDS},'val fixed',rows[0]['val_ber_best_fixed'],round(time.time()-t0),'s',flush=True)

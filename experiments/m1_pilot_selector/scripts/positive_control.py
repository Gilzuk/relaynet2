"""Can this selector learn to switch at all?  Synthetic control, not a receiver result.
In the L=7 families the T and N error counts are exchanged, so the best combination there is NN instead of TT.
Features are untouched. The same training code must then find the two groups from pilots alone."""
from train_selector import *
def swap(E,A): E=E.copy(); k=A>=8; E[k]=E[k][:,::-1]; return E
t0=time.time(); S=CFG['snr_db_primary']; F,E,A=data('seltrain',S,0); Fv,Ev,Av=data('selval',S,0); Ft,Et,At=data('test',S,0)
E,Ev,Et=swap(E,A),swap(Ev,Av),swap(Et,At); mean,std=F.mean(0),F.std(0)+1e-9; X,Xv,Xt=[inputs(f,a,'joint',mean,std) for f,a in((F,A),(Fv,Av),(Ft,At))]
net=min((fit_one(X,E,Xv,Ev,'joint',h,wd,TAG['selinit']+500+j) for j,(h,wd) in enumerate(CAND) if wd==0.),key=lambda r:r[1])[0]
with torch.no_grad(): c=net(torch.tensor(Xt)).argmax(1).numpy()
fx=np.r_[E,Ev].mean(0).argmin(); b=Et[np.arange(len(Et)),c].mean()/N; r=dict(control='labels exchanged in L=7 families',best_fixed=COMBOS[fx],ber_best_fixed=Et[:,fx].mean()/N,ber_selector=b,ber_family_lookup=np.where(At>=8,Et[:,3],Et[:,0]).mean()/N,ber_oracle=Et.min(1).mean()/N,share_correct_group=float(np.mean((c==3)==(At>=8))))
p=ROOT/'results'/'positive_control.json'; p.write_text(json.dumps(r,indent=1)+'\n'); manifest('selector','positive_control',[p],{'selinit':TAG['selinit']+500},t0); print(r)

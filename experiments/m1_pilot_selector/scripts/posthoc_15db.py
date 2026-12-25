"""Post hoc diagnosis of the 15 dB joint selector (training blocks only; no test data).  python posthoc_15db.py > ../logs/posthoc_15db.txt"""
from train_selector import *
F,E,A=data('seltrain',15,0); m,s=F.mean(0),F.std(0)+1e-9; X=torch.tensor(inputs(F,A,'joint',m,s)); Et=torch.tensor(E,dtype=torch.float32); L3=torch.tensor(A<4)
print('L3 T0..T2 costs',[E[A==i].mean(0).round(3).tolist() for i in range(4)])
for seed in (1,2):
    torch.manual_seed(seed); net=Net(40,0,'joint'); opt=torch.optim.Adam(net.parameters(),2e-3); sc=Et.mean()
    for ep in range(12):
        with torch.no_grad(): p=net(X).softmax(1); print(seed,ep,'L3',p[L3].mean(0).numpy().round(3),'rest',p[~L3].mean(0).numpy().round(3),'loss',float((p*Et).sum(1).mean()),flush=True)
        for ix in torch.randperm(len(X)).split(512):
            opt.zero_grad(); ((net(X[ix]).softmax(1)*Et[ix]).sum(1)/sc).mean().backward(); opt.step()
# upper-bound of what features could justify: does any pilot-only rule beat TT inside L3?
d=E[A<4]; print('L3 TT',d[:,0].mean(),'best alt',d.mean(0)[1:].min())
w=net.f.weight.detach().numpy(); b=net.f.bias.detach().numpy(); mu=X[L3].mean(0).numpy(); c=np.load(ROOT/'features/seltrain_snr15_fit0.npz')['names']; k=np.argsort(-abs((w[0]-w[1])*mu))[:6]; print([(c[i],round(float((w[0]-w[1])[i]*mu[i]),2)) for i in k])

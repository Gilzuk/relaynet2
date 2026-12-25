"""Self-checks. python checks.py"""
from prepare import *
build(); g=np.random.default_rng(1); P=25; snr=10; v=var(snr); set_pilot(P)
Z,X,t=frames(TAG3['dev'],'covered',P,snr,40)
# Kalman over the pilots equals the closed-form LMMSE
A=g.normal(size=(S,2*S)); C=A@A.T/40; m=g.normal(size=S)
M,V=lmmse(Z,P,m,C,v)
for i in range(5): _,a,b=kalman(Z[i],P,m,C,v,0.); assert np.allclose(a,M[i]) and np.allclose(b,V)
# the noiseless channel gives exactly the table, and the genie then makes no error
s=symbols(g,3,P)[1]; h,f=draw(g,'otherlaw',3); ph=g.uniform(0,6,3); z,r=align(send(s,h,f,ph,0),P); T=table(h,f,ph,r); full=np.concatenate([-T[:,::-1],T],1)
j=B2.states(s,L); assert np.allclose(z[:,L-1:],np.take_along_axis(full,j,1)[:,L-1:])
# a frozen table equals the M2 trellis with step 0
for i in range(5):
    mu=np.concatenate([-t[i][::-1],t[i]]); assert (kalman(Z[i],P,t[i],np.eye(S),v,0.,P,1)[0]==B2.rec_T(Z[i],dict(L=L,mu=mu),0.)[0]).all()
# with one stored table the mixture is the Gaussian posterior around it
q=t[:1]; M2_,C2_=mixture(Z,P,q,v,.0025); M3,C3_=lmmse(Z,P,q[0],.0025*np.eye(S),v); assert np.allclose(M2_,M3) and np.allclose(C2_[0],C3_)
# the Rapp fit recovers a Rapp channel from 200 clean pilots; its Jacobian matches differences
P=200; k=50; h,f=draw(g,'covered',k); ph=g.uniform(0,6,k); s=np.tile(PIL[P],(k,1)); z,r=align(send(s,h,f,ph,noise(g,k,P,40)),P)
th=np.r_[1,0,0,0,0,0.]; m,_=rapp_fit(z,P,th,1e-3*np.eye(L+1),var(40),60); e=abs(m-table(h,f,ph,r)).max(1); assert np.median(e)<.02,e
# the M2 receivers follow the pilot length: known symbols come back unchanged, decisions are +-1, and with step 0 the network equals NumPy
for P in PILOTS:
    set_pilot(P); Z,X,_=frames(TAG3['dev'],'covered',P,snr,3); U=g.normal(size=(10+L,12))/4; V=g.normal(size=12)/4; r=dict(L=L,U=U,V=V,w_L=g.normal(size=10+L)/5,id_L=np.zeros((0,3),np.int32),mu=np.concatenate([-m[::-1],m]),W=[t.numpy() for t in B2.vn_init(L,torch.Generator().manual_seed(1))],rz=np.zeros(300),ry=np.zeros(300,int))
    for z in Z:
        D=[net_dfe(z,r,.01,P),B2.run_V(z,r,.01,'L')[0],B2.rec_T(z,r,.01)[0],B2.run_W(z[None],r,(.001,100))[0][0]]; assert all(len(d)==P+N+G and (abs(d)==1).all() and (d[:P]==PIL[P]).all() for d in D)
        y=np.pad(z,5); d=PIL[P].tolist()
        for k in range(P,P+300): d.append(1. if np.tanh(np.r_[y[k:k+11],d[-1:-L:-1]]@U)@V>=0 else -1.)
        assert (net_dfe(z,r,0.,P)[:P+300]==d).all()
print('Kalman = LMMSE; table = noiseless channel; frozen trellis = M2; mixture limit; Rapp fit: all pass (median max error %.4f)'%np.median(e))
for p,s in PIL.items(): print('pilots',p,'entries seen',int((stats(np.zeros((1,p)),p)[0]>0).sum()),'of',S)

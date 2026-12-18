from study import *
nets=dict(np.load('weights.npz'))
b=20000
g=np.random.default_rng([917521,b]);x=g.choice([-1.,1.],n);p=x[:P].copy()
noise=(g.normal(size=n)+1j*g.normal(size=n))/np.sqrt(2)*10**(-14/20)
H=pair(b,120,60,70)[0];y=link(x,H,noise,1.2)
for name,m in modes.items():
 w=nets.get(name)
 d,mu,skip,_=rx(y,p,m,.05,w)
 assert np.array_equal(rx(x.astype(complex),p,m,.05,w)[0][P:],x[P:])
 assert np.array_equal(d[:9001],rx(np.r_[y[:9013],np.zeros(n-9013,complex)],p,m,.05,w)[0][:9001])
 if m not in [0,5]:continue
 u=np.zeros(46);z=np.pad(y,(4,12));fb=np.zeros(12);ref=[];ms=.2;low=.1;steps=[]
 for k in range(n):
  a=np.r_[z[k:k+17].view(float),fb]
  q=u@a;decision=1 if q>=0 else -1;ref.append(decision)
  target=x[k] if k<P else decision
  err=target-q;energy=.01+a@a;rate=.5
  if k>=P:
   rate=.05
   if m==5:
    f=np.array([abs(q),ms,low,energy])
    rate*=np.clip(np.maximum(0,w[:16].reshape(4,4)@f+w[16:20])@w[20:24]+w[24],0,1)
   steps.append(rate)
  ms+=(err*err-ms)/32;low+=((abs(q)<.5)-low)/32
  u+=rate*err/energy*a
  fb=np.r_[target,fb[:-1]]
 assert np.array_equal(ref,d)
 assert np.isclose(mu,np.mean(steps)) and skip==steps.count(0)
print('clean and lookahead checks passed for all methods, NumPy reference verified for fixed and NN')

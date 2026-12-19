from run import *
g=np.random.default_rng(8291)
x=g.choice([-1.,1.],n);pil=x[:P].copy()
h=np.zeros((401,13),complex);h[:,0]=1
assert np.array_equal(link(x,h,np.zeros(n,complex),0),x)
for m in range(4):
 assert np.array_equal(rx(x.astype(complex),pil,m)[0][P:],x[P:])
H,*_=pair(20001,120,60,20)
y=link(x,H,(g.normal(size=n)+1j*g.normal(size=n))*.1,1.2)
d=rx(y,pil,0)[0]
u=np.zeros(46);z=np.pad(y,(4,12));fb=np.zeros(12);ref=[]
for k in range(n):
 a=np.r_[z[k:k+17].view(float),fb]
 q=u@a; decision=1 if q>=0 else -1;ref.append(decision)
 b=x[k] if k<P else decision
 u+=((.5 if k<P else .05)*(b-q)/(.01+a@a))*a
 fb=np.r_[b,fb[:-1]]
assert np.array_equal(ref,d)
for k in range(4):
 z=y.copy();z[9013:]=0
 assert np.array_equal(rx(z,pil,k)[0][:9001],rx(y,pil,k)[0][:9001])
print('Identity, clean decoding, reference NLMS and lookahead checks passed')

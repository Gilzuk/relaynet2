from run import *
g=np.random.default_rng(413);x=g.choice([-1.,1.],n);p=x[:P].copy()
H=pair(51234,120,60,20)[0];H[240:]*=np.exp(1j*np.pi/4)
y=link(x,H,(g.normal(size=n)+1j*g.normal(size=n))*.14,.65)
for label,m,j in names:
 d,s=rx(y,p,m,j)
 assert np.array_equal(rx(x.astype(complex),p,m,j)[0][P:],x[P:])
 assert np.array_equal(d[:9001],rx(np.r_[y[:9013],np.zeros(n-9013,complex)],p,m,j)[0][:9001])
 if label not in ('NN-Balanced','Fixed','Skip-Eco','Margin-Safe'):continue
 a=np.zeros(46);past=np.zeros(12);z=np.pad(y,(4,12));qref=[];counts=np.zeros(4)
 fast=slow=.2;lo=.1
 for t in range(n):
  v=np.r_[z[t:t+17].view(float),past]
  q=a@v;b=1 if q>=0 else -1;qref.append(b)
  target=x[t] if t<P else b;e=target-q
  E=.01+v@v;mu=.5 if t<P else .05
  if t>=P and m>=2:
   jump=fast>2*slow
   if jump:mu=.1;counts[2]+=1
   if not jump and e*e<[.16,.64,1.96][j]*slow:mu=0;counts[0]+=1
   elif m>=3 and abs(q)<min(.9,[.45,.30,.15][j]+1.5*fast):
    counts[1]+=1
    if m==3:mu*=min(1,2*abs(q))
    else:
     vals=np.array([abs(q),fast,lo,E]);mu*=np.clip(net[20:24]@np.maximum(0,net[:16].reshape(4,4)@vals+net[16:20])+net[24],0,1)
    counts[3]+=mu==0
  a+=mu*e/E*v
  fast+=(e*e-fast)/32;slow+=(e*e-slow)/512;lo+=((abs(q)<.5)-lo)/32
  past=np.r_[target,past[:-1]]
 assert np.array_equal(qref,d) and np.array_equal(counts,s),label
print('Checks passed')

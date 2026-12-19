from acquisition import *
for name,rate in scenes:
 x,H,N=inputs(name,rate,70,8)
 t=np.cumprod(x);K=H[0].shape[1]
 y=forward(t,H[0],N[0])
 for i in (0,11,300,4001,19999):
  val=sum(np.interp(i,grid,H[0][:,k])*t[i+k-K+13] for k in range(K) if 0<=i+k-K+13<len(t))
  np.testing.assert_allclose(y[i]-N[0][i],val/np.sqrt(1+(abs(val)/1.2)**2),atol=1e-12)
  v=0
  for k in range(K):
   j=i-k+K-13
   if 0<=j<len(t):v+=np.real(np.interp(j,grid,H[0][:,k]).conjugate()*y[j])
  assert np.sign(v)==decode(y,H[0],8,'MF')[i]
for k in range(4):
 truth=t[:700].copy();z=y[:700]
 d=get(z,truth,256,k)
 truth[256:]*=-1
 np.testing.assert_array_equal(d,get(z,truth,256,k))
 A,B=(5,5) if k==0 else (16,112)
 F=[2,0,100,100][k]
 size=2*(A+B+1)+F
 w=np.zeros(size)
 if k==3:
  w=.01*np.sin(np.arange(1,5)[:,None]*np.arange(1,size+1)*1.61803398875)
  v=np.ones(4)*.5
 data=np.pad(z,(A,B))
 for i in range(700):
  ff=data[i:i+A+B+1].view(float)
  fb=np.array([0 if j<0 else (t[j] if j<256 else d[j]) for j in range(i-1,i-F-1,-1)])
  inp=np.r_[ff,fb]
  if k<3:q=inp@w;G=inp;norm=.01+inp@inp
  else:
   a=np.tanh(w@inp);q=a@v;G=np.outer(v*(1-a*a),inp);norm=.01+(G*G).sum()+a@a
  assert (1 if q>=0 else -1)==d[i]
  lr=(.5*(t[i]-q) if i<256 else .05*(d[i]-q))/norm
  w+=lr*G
  if k==3:v+=lr*a
print('PASS direct convolution, adjoint, 2800 sequential decisions, payload-label independence')

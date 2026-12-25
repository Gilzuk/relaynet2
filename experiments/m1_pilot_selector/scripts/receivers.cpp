// Two receivers with the same input z (phase-corrected real samples), the same five-symbol look-ahead,
// the same known prefix of P symbols and the same decision-directed adaptation rule family.
#include <cmath>
#include <algorithm>
#include <vector>
// Table index j holds L bits, newest symbol in bit 0. mu[~j] = -mu[j].
// res[k] (k<P) = z[k]-mu[j] before the update, on the known prefix.
extern "C" void trellis(int n,int P,int L,int lag,const double*z,const double*s,const double*mu0,double step,double*d,double*res){
 const int J=1<<L,S=J>>1,M=J-1;
 std::vector<double> mu(mu0,mu0+J),cost(S,1e30),f(S);
 std::vector<unsigned> path(S,0),p(S);
 auto upd=[&](int j,double y){mu[j]+=step*(y-mu[j]);mu[M^j]=-mu[j];};
 unsigned h=0;
 for(int k=0;k<P;k++){
  h=(h<<1)|(s[k]>0);d[k]=s[k];
  if(k>=L-1){int j=h&M;if(res)res[k]=z[k]-mu[j];upd(j,z[k]);}
  else if(res)res[k]=0;
 }
 cost[h&(S-1)]=0;path[h&(S-1)]=h;
 for(int t=P;t<n;t++){
  for(int q=0;q<S;q++){
   int a=q>>1,b=a|(S>>1);
   double e=z[t]-mu[q],g=z[t]-mu[q|S],u=cost[a]+e*e,v=cost[b]+g*g;
   if(v<u){f[q]=v;p[q]=(path[b]<<1)|(q&1);}else{f[q]=u;p[q]=(path[a]<<1)|(q&1);}
  }
  cost.swap(f);path.swap(p);
  int best=std::min_element(cost.begin(),cost.end())-cost.begin();
  int i=t-lag;
  if(i>=P){
   d[i]=(path[best]>>lag)&1?1:-1;
   int j=0;for(int l=L-1;l>=0;l--)j=2*j+(d[i-l]>0);
   upd(j,z[i]);
  }
  if(t==n-1)for(int l=0;l<lag&&t-l>=P;l++)d[t-l]=(path[best]>>l)&1?1:-1;
 }
}
// Inputs: 11 samples z[k-5..k+5], then F past decisions. Output tanh(V'tanh(U'x)). q[k] = soft output.
// NLMS on the output layer only, through the output tanh. Known symbols train it for k<P.
extern "C" void ndfe(int n,int P,int F,int H,const double*z,const double*s,const double*U,const double*V,double step,double*d,double*q){
 const int D=11+F;std::vector<double> v(V,V+H),a(H),x(D);
 for(int k=0;k<n;k++){
  for(int r=0;r<11;r++){int i=k+r-5;x[r]=(i>=0&&i<n)?z[i]:0;}
  for(int r=0;r<F;r++)x[11+r]=k-1-r>=0?d[k-1-r]:1;
  std::fill(a.begin(),a.end(),0.);
  for(int r=0;r<D;r++)for(int h=0;h<H;h++)a[h]+=x[r]*U[r*H+h];
  double o=0,E=.01;
  for(int h=0;h<H;h++){a[h]=std::tanh(a[h]);o+=a[h]*v[h];E+=a[h]*a[h];}
  o=std::tanh(o);if(q)q[k]=o;
  d[k]=k<P?s[k]:(o>=0?1:-1);
  if(step>0){double g=step*(d[k]-o)*(1-o*o)/E;for(int h=0;h<H;h++)v[h]+=g*a[h];}
 }
}

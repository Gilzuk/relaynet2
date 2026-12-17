#include <cmath>
#include <algorithm>
#include <complex>
using C=std::complex<double>;
extern "C" void net(int n,const C*z,const double*w,double*d,int mode){
 double W[24][12]={},v[12];
 std::copy(w+156,w+168,v);
 for(int r=0;r<13;r++)std::copy(w+12*r,w+12*r+12,W[r]);
 for(int i=0;i<5;i++)d[i]=1;
 int R=mode==2?24:13;
 for(int i=5;i<n;i++){
  double x[24],a[12]={},q=0,S=.01,P=0;
  for(int r=0;r<11;r++){x[r]=z[i+r-5].real();x[r+13]=z[i+r-5].imag();}
  x[11]=d[i-1];x[12]=d[i-2];
  for(int r=0;r<R;r++){
   P+=x[r]*x[r];
   for(int k=0;k<12;k++)a[k]+=x[r]*W[r][k];
  }
  double g[12],G=0;
  for(int k=0;k<12;k++){
   a[k]=std::tanh(a[k]);q+=a[k]*v[k];S+=a[k]*a[k];
   g[k]=(1-a[k]*a[k])*v[k];G+=g[k]*g[k];
  }
  d[i]=q>=0?1:-1;
  if(mode==0)continue;
  double step=.04*(d[i]-q)/(S+(mode==2?P*G:0));
  for(int k=0;k<12;k++)v[k]+=step*a[k];
  if(mode==2)for(int r=0;r<R;r++)for(int k=0;k<12;k++)W[r][k]+=step*x[r]*g[k];
 }
}
template<int L>void run(int n,const C*y,const C*M,double*d){
 constexpr int K=1<<(L-1);
 C mu[2*K];std::copy(M+2*K*(L-1),M+2*K*L,mu);
 double cost[K]={},f[K];unsigned path[K]={},p[K];
 for(int t=0;t<n;t++){
  auto a=t<L-1?M+2*K*t:mu;
  for(int k=0;k<K;k++){
   int j=2*k%K;
   double u=cost[j]+std::norm(y[t]-a[2*k]),v=cost[j+1]+std::norm(y[t]-a[2*k+1]);
   f[k]=std::min(u,v);p[k]=(path[j+(v<u)]<<1)|(k>>(L-2));
  }
  std::copy(f,f+K,cost);std::copy(p,p+K,path);
  if(t<5)continue;
  int k=std::min_element(cost,cost+K)-cost;
  d[t-5]=2*int((path[k]>>5)&1)-1;
  if(t>=L+4){
   int j=0;for(int r=0;r<L;r++)j=2*j+(d[t-5-r]>0);
   mu[j]+=.04*(y[t-5]-mu[j]);mu[2*K-1-j]=-mu[j];
  }
  if(t==n-1)for(int j=0;j<5;j++)d[t-j]=2*int((path[k]>>j)&1)-1;
 }
}
extern "C" void track(int n,const C*y,const C*M,double*d,int L){
 if(L==3)run<3>(n,y,M,d);
 if(L==5)run<5>(n,y,M,d);
 if(L==7)run<7>(n,y,M,d);
 if(L==9)run<9>(n,y,M,d);
}

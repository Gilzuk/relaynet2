#include <cmath>
#include <algorithm>
#include <complex>
using C=std::complex<double>;
// z includes five zeros on the right. One model, one stream.
extern "C" void feedback(int n,const double*z,const double*w,double*d){
 for(int i=0;i<5;i++)d[i]=1;
 for(int i=5;i<n;i++){
  double a[12]={};
  for(int r=0;r<13;r++){
   double x=r<11?z[i+r-5]:d[i+10-r];
   for(int j=0;j<12;j++)a[j]+=x*w[12*r+j];
  }
  double v=0;
  for(int j=0;j<12;j++)v+=std::tanh(a[j])*w[156+j];
  d[i]=v>=0?1:-1;
 }
}
// Templates in binary order (new, last, previous). Start in arbitrary state
// with zero metrics; first two branch tables contain zero-memory responses.
extern "C" void sequence(int n,const C*y,const C*mu,int varying,double*d){
 C online[8];std::copy(mu+16,mu+24,online);
 double cost[4]={};unsigned path[4]={};
 for(int t=0;t<n;t++){
  const C*a=(varying==2 && t>=2)?online:mu+8*(varying==1?t:std::min(t,2));
  double f[4];unsigned p[4];
  for(int k=0;k<4;k++){
   int j=2*(k&1);
   double l=cost[j]+std::norm(y[t]-a[2*k]),r=cost[j+1]+std::norm(y[t]-a[2*k+1]);
   f[k]=std::min(l,r);p[k]=(path[j+(r<l)]<<1)|(k>>1);
  }
  std::copy(f,f+4,cost);std::copy(p,p+4,path);
  if(t>=5){
   int b=std::min_element(cost,cost+4)-cost;
   d[t-5]=2*int((path[b]>>5)&1)-1;
   if(varying==2 && t>=7){
    int j=4*(d[t-5]>0)+2*(d[t-6]>0)+(d[t-7]>0);
    online[j]+=.04*(y[t-5]-online[j]);online[7-j]=-online[j];
   }
   if(t==n-1)for(int j=0;j<5;j++)d[t-j]=2*int((path[b]>>j)&1)-1;
  }
 }
}

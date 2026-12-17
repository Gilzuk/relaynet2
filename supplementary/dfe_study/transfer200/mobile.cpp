#include <complex>
#include <algorithm>
using C=std::complex<double>;
extern "C" void mobile(int n,const double*x,const C*h,const C*noise,C*y){
 for(int i=0;i<n;i++){
  const C*a=h+32*(i/50);
  double f=(i%50)*.02,r=0,q=0;
  for(int k=0;k<32;k++){
   double s=x[i+k];
   r+=s*(a[k].real()+f*(a[k+32].real()-a[k].real()));
   q+=s*(a[k].imag()+f*(a[k+32].imag()-a[k].imag()));
  }
  y[i]=C(r,q)/std::sqrt(1+(r*r+q*q)/1.44)+noise[i];
 }
}
// Survivor feedback for omitted oldest bit. path low bit is newest.
extern "C" void reduced(int n,const C*y,const C*M,double*d){
 C mu[8];std::copy(M+16,M+24,mu);
 double cost[2]={};unsigned path[2]={0,1};
 for(int t=0;t<n;t++){
  const C*a=t<2?M+8*t:mu;
  double f[2];unsigned p[2];
  for(int k=0;k<2;k++){
   double u=cost[0]+std::norm(y[t]-a[4*k+((path[0]>>1)&1)]);
   double v=cost[1]+std::norm(y[t]-a[4*k+2+((path[1]>>1)&1)]);
   f[k]=std::min(u,v);p[k]=(path[v<u]<<1)|k;
  }
  std::copy(f,f+2,cost);std::copy(p,p+2,path);
  if(t<5)continue;
  int k=f[1]<f[0];d[t-5]=2*int((path[k]>>5)&1)-1;
  if(t>=7){
   int j=4*(d[t-5]>0)+2*(d[t-6]>0)+(d[t-7]>0);
   mu[j]+=.04*(y[t-5]-mu[j]);mu[7-j]=-mu[j];
  }
  if(t==n-1)for(int j=0;j<5;j++)d[t-j]=2*int((path[k]>>j)&1)-1;
 }
}

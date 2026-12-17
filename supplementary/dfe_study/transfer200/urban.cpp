#include <complex>
#include <cmath>
using C=std::complex<double>;
extern "C" void linkwide(int n,int K,const double*x,const C*h,const C*noise,C*y){
 for(int i=0;i<n;i++){
  const C*a=h+K*(i/50);
  double f=(i%50)*.02,r=0,q=0;
  for(int k=0;k<K;k++){
   double s=x[i+k];
   r+=s*(a[k].real()+f*(a[k+K].real()-a[k].real()));
   q+=s*(a[k].imag()+f*(a[k+K].imag()-a[k].imag()));
  }
  y[i]=C(r,q)/std::sqrt(1+(r*r+q*q)/1.44)+noise[i];
 }
}
extern "C" void matchwide(int n,int K,const C*y,const C*h,double*z){
 for(int i=0;i<n;i++){
  const C*a=h+K*(i/50);double f=(i%50)*.02;
  for(int k=0;k<K;k++)
   z[i+k]+=y[i].real()*(a[k].real()+f*(a[k+K].real()-a[k].real()))+y[i].imag()*(a[k].imag()+f*(a[k+K].imag()-a[k].imag()));
 }
}
#include <cmath>
#include <algorithm>
#include <complex>
using C=std::complex<double>;
extern "C" void compact(int n,const C*z,const double*w,double*d,int mode,int H,int D){
 double W[24][12]={},v[12];
 std::copy(w+D*H,w+(D+1)*H,v);
 for(int r=0;r<D;r++)std::copy(w+H*r,w+H*r+H,W[r]);
 for(int i=0;i<5;i++)d[i]=1;
 int R=mode==2?24:D;
 for(int i=5;i<n;i++){
  double x[24],a[12]={},q=0,S=.01,P=0;
  for(int r=0;r<11;r++){x[r]=z[i+r-5].real();x[r+13]=z[i+r-5].imag();}
  x[11]=d[i-1];x[12]=d[i-2];
  for(int r=0;r<R;r++){
   P+=x[r]*x[r];
   for(int k=0;k<H;k++)a[k]+=x[r]*W[r][k];
  }
  double g[12],G=0;
  for(int k=0;k<H;k++){
   a[k]=std::tanh(a[k]);q+=a[k]*v[k];S+=a[k]*a[k];
   g[k]=(1-a[k]*a[k])*v[k];G+=g[k]*g[k];
  }
  d[i]=q>=0?1:-1;
  if(mode==0)continue;
  double step=.04*(d[i]-q)/(S+(mode==2?P*G:0));
  for(int k=0;k<H;k++)v[k]+=step*a[k];
  if(mode==2)for(int r=0;r<R;r++)for(int k=0;k<H;k++)W[r][k]+=step*x[r]*g[k];
 }
}

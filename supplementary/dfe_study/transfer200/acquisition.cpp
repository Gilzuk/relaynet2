#include <cmath>
#include <complex>
#include <algorithm>
using C=std::complex<double>;
// Causal updates in decision order. Inputs include future observations at the stated delay.
// Pre-update sign decisions are kept separate from the known prefix.
template<int A,int B,int F,int H> void learn(int n,int P,const C*y,const double*s,double*d){
 constexpr int R=A+B+1,D=2*R+F;
 double W[H][D]={},v[H]={},x[D];
 for(int j=0;j<H;j++){v[j]=.5;if(H>1)for(int i=0;i<D;i++)W[j][i]=.01*std::sin((j+1)*(i+1)*1.61803398875);}
 for(int t=0;t<n;t++){
  for(int i=0;i<R;i++){
   int l=t+i-A;C z=(l<0||l>=n)?C(0):y[l];
   x[2*i]=z.real();x[2*i+1]=z.imag();
  }
  for(int i=0;i<F;i++){
   int l=t-i-1;x[2*R+i]=l<0?0:(l<P?s[l]:d[l]);
  }
  double E=.01;
  for(double u:x)E+=u*u;
  double q=0,a[H],g[H],norm=.01;
  for(int j=0;j<H;j++){
   double r=0;
   for(int i=0;i<D;i++)r+=W[j][i]*x[i];
   if(H==1){q=r;g[j]=1;norm=E;}
   else{
    a[j]=std::tanh(r);q+=a[j]*v[j];g[j]=v[j]*(1-a[j]*a[j]);
    norm+=g[j]*g[j]*(E-.01)+a[j]*a[j];
   }
  }
  d[t]=q>=0?1:-1;
  double eta=(t<P?.5:.05)*((t<P?s[t]:d[t])-q)/norm;
  for(int j=0;j<H;j++){
   double c=eta*g[j];
   for(int i=0;i<D;i++)W[j][i]+=c*x[i];
   if(H>1)v[j]+=eta*a[j];
  }
 }
}
extern "C" void acquire(int n,int P,int mode,const C*y,const double*s,double*d){
 if(mode==0)learn<5,5,2,1>(n,P,y,s,d);
 if(mode==1)learn<16,112,0,1>(n,P,y,s,d);
 if(mode==2)learn<16,112,100,1>(n,P,y,s,d);
 if(mode==3)learn<16,112,100,4>(n,P,y,s,d);
}

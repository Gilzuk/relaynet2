#include <complex>
#include <cmath>
#include <algorithm>
using C=std::complex<double>;
extern "C" void propagate(int n,int K,const double*x,const C*h,const C*noise,C*y,double A){
 for(int i=0;i<n;i++){
  const C*a=h+K*(i/50);double f=(i%50)*.02;C s=0;
  for(int k=0;k<K;k++)s+=x[i+k]*(a[k]+f*(a[k+K]-a[k]));
  y[i]=(A==0?s:s/std::sqrt(1+std::norm(s)/(A*A)))+noise[i];
 }
}
// Branch 0: plain, 1: linear residual, 2: neural residual, 3: cubic.
extern "C" int detect(int n,int P,const C*y,const double*pil,int mode,double*d,int*stats,double*buf){
 double b[46]={},w[4][8],v[4]={},l[8]={};int used=0;
 for(int j=0;j<4;j++)for(int k=0;k<8;k++)w[j][k]=.45*std::sin(1.618*(j+1)*(k+1));
 for(int t=0;t<n;t++){
  double x[46];
  for(int j=0;j<17;j++){
   int i=t+j-4; C z=(i<0||i>=n)?C(0):y[i];x[2*j]=z.real();x[2*j+1]=z.imag();
  }
  for(int k=0;k<12;k++){int i=t-k-1;x[34+k]=i<0?0:(i<P?pil[i]:d[i]);}
  double q=0,E=.01;for(int k=0;k<46;k++){q+=b[k]*x[k];E+=x[k]*x[k];}
  double f=q;
  if(mode && t>=1024 && (t<P||std::abs(q)<.5)){
   if(t>=P)used++;
   double u[8]={q,x[8],x[9],x[10],x[11],x[34],x[35],x[36]},a[4],z=0;
   if(mode==2){
    for(int j=0;j<4;j++){double r=0;for(int k=0;k<8;k++)r+=w[j][k]*u[k];a[j]=std::tanh(r);z+=a[j]*v[j];}
   }else{
    if(mode==3){double e=x[8]*x[8]+x[9]*x[9];u[3]=e*x[8];u[4]=e*x[9];u[7]=q*q*q;}
    for(int k=0;k<8;k++)z+=l[k]*u[k];
   }
   f+=std::clamp(z,-.5,.5);
   if(t<P){
    double mu=.006*(pil[t]-q-z);
    if(mode==2){
     for(int j=0;j<4;j++){
      double g=mu*v[j]*(1-a[j]*a[j]);v[j]+=mu*a[j];
      for(int k=0;k<8;k++)w[j][k]+=g*u[k];
     }
    }else for(int k=0;k<8;k++)l[k]+=mu*u[k];
   }
  }
  buf[t]=q;buf[t+n]=f;d[t]=q>=0?1:-1;
  if(t<P)stats[t/128]+=d[t]!=pil[t];
  double eta=(t<P?.5:.05)*((t<P?pil[t]:d[t])-q)/E;
  for(int k=0;k<46;k++)b[k]+=eta*x[k];
 }
 return used;
}

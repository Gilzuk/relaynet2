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
extern "C" void detect(int n,int P,const C*y,const double*pil,int mode,int profile,const double*net,double*d,int*s){
 double w[46]={},fast=.2,slow=.2,low=.1;
 const double cut[]={.16,.64,1.96},base[]={.45,.30,.15};
 for(int t=0;t<n;t++){
  double x[46];
  for(int j=0;j<17;j++){
   int i=t+j-4; C z=(i<0||i>=n)?C(0):y[i];x[2*j]=z.real();x[2*j+1]=z.imag();
  }
  for(int k=0;k<12;k++){int i=t-k-1;x[34+k]=i<0?0:(i<P?pil[i]:d[i]);}
  double q=0;for(int k=0;k<46;k++)q+=w[k]*x[k];
  d[t]=q>=0?1:-1;
  double err=(t<P?pil[t]:d[t])-q, sq=err*err,mag=std::abs(q),mu=t<P?.5:.05;
  bool skip=false,gate=false;
  if(t>=P && mode>=2){
   bool alert=fast>2*slow;
   skip=!alert && sq<cut[profile]*slow;
   if(alert){mu=.10;s[2]++;}
   if(!skip && mode>=3){
    double tau=std::min(.9,base[profile]+1.5*fast);
    gate=mag<tau;
   }
  }
  if(mode==1 && t>=P)gate=mag<.5;
  if(!skip){
   double E=.01;for(double v:x)E+=v*v;
   if(gate){
    s[1]++;
    if(mode==3)mu*=std::min(1.,2*mag);
    else{
     double a[]={mag,fast,low,E};double z=net[24];
     for(int j=0;j<4;j++){
      double r=net[16+j];for(int i=0;i<4;i++)r+=net[j*4+i]*a[i];
      z+=net[20+j]*std::max(0.,r);
     }
     mu*=std::clamp(z,0.,1.);
    }
   }
   if(mu>0){
    double eta=mu*err/E;for(int k=0;k<46;k++)w[k]+=eta*x[k];
   }else s[3]++;
  }else s[0]++;
  if(mode!=0)fast+=(sq-fast)/32.;
  if(mode>=2)slow+=(sq-slow)/512.;
  if(mode==1||mode==4)low+=((mag<.5)-low)/32.;
 }
}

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
extern "C" int detect(int n,int P,const C*y,const double*pil,int mode,double*d,double*stats,double rate,const double*net,double*log){
 double b[46]={},mse=.2,low=.1; int skipped=0; double held=.5; bool event=mode==6; int period=1; if(mode>5)mode=5;
 for(int t=0;t<n;t++){
  double x[46];
  for(int j=0;j<17;j++){
   int i=t+j-4; C z=(i<0||i>=n)?C(0):y[i];x[2*j]=z.real();x[2*j+1]=z.imag();
  }
  for(int k=0;k<12;k++){int i=t-k-1;x[34+k]=i<0?0:(i<P?pil[i]:d[i]);}
  double q=0,E=.01;for(int k=0;k<46;k++){q+=b[k]*x[k];E+=x[k]*x[k];}
  d[t]=q>=0?1:-1;
  double err=(t<P?pil[t]:d[t])-q;
  double mu=.5;
  if(t>=P){
   if(!event || std::abs(q)<.5){if(event)stats[1]++;
   mu=rate;
   if(mode==1)mu*=std::min(1.,2*std::abs(q));
   if(mode==2)mu*=std::clamp(8*mse,.2,1.);
   if(mode>=3){
    double a[4]={std::abs(q),mse,low,E};
    if(mode==3){ if((t-P)%40==0)for(double f:a)*log++=f; }
    else {
     double z=0;
     if(mode==4){z=net[4];for(int i=0;i<4;i++)z+=net[i]*a[i];}
     if(mode==5){
      z=net[24];
      for(int j=0;j<4;j++){
       double r=net[16+j];for(int i=0;i<4;i++)r+=net[j*4+i]*a[i];
       z+=net[20+j]*std::max(0.,r);
      }
     }
     mu*=std::clamp(z,0.,1.);
    }
   }
   held=mu;}else mu=rate;
   stats[0]+=mu;
  }
  if(mode>=2)mse+=.03125*(err*err-mse);
  if(mode>=3)low+=.03125*((std::abs(q)<.5)-low);
  if(mu==0){skipped++;continue;}
  double eta=mu*err/E;
  for(int k=0;k<46;k++)b[k]+=eta*x[k];
 }
 return skipped;
}

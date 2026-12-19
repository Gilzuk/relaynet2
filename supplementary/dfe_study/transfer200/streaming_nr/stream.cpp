#include <algorithm>
#include <cstdint>
#include <cmath>
#include <complex>
using C=std::complex<double>;
// Output scores before any use of the label at this time. The caller supplies
// zeros for unknown labels, and +/-1 only at known pilot positions.
extern "C" void fec(int N,const double*y,double*out){
 for(int b=0;b<N;b++){
  int back[202][4];double m[4]={0,1.e30,1.e30,1.e30};
  for(int i=0;i<202;i++){
   double q[4]={1.e40,1.e40,1.e40,1.e40};
   for(int s=0;s<4;s++)for(int a=0;a<2;a++){
    int r=(s<<1)|a,j=r&3;
    auto sign=[](int v){return 1-2*__builtin_parity(v);};
    double cost=m[s]-sign(r)*y[404*b+2*i]-sign(r&5)*y[404*b+2*i+1];
    if(cost<q[j]){q[j]=cost;back[i][j]=s;}
   }
   std::copy(q,q+4,m);
  }
  int j=0;
  for(int i=201;i>=0;i--){if(i<200)out[200*b+i]=1-2*(j&1);j=back[i][j];}
 }
}


#include <chrono>
using Clock=std::chrono::steady_clock;
template<int H,int bits=0,int recover=0> void online(int n,int mode,const C*y,const double*pilot,const double*teacher,double*d,double*score,const int*perm,double*info,double*tx,double*times){
 auto start=Clock::now();
 auto ns=[&](){return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();};
 double sign=1;

 constexpr int D=46;constexpr bool neural=H>1;
 double W[H][D]={},v[H]={},x[D];
 for(int j=0;j<H;j++){v[j]=.5;if(neural)for(int i=0;i<D;i++)W[j][i]=.01*std::sin((j+1)*(i+1)*1.61803398875);}
 int bad=0,epochs=0;
 for(int t=0;t<4096+404*38;t++){
  int m=t<4096?64:101;
  if((t<4096?t:t-4096)%m==0){
    while(ns()<100LL*(t+m+12)){}
  }

  if(recover && t>=4096 && t%2048==0 && !epochs) bad=0;
  for(int i=0;i<17;i++){
   int l=t+i-4;C z=(l<0||l>=n)?C(0):y[l];
   x[2*i]=z.real();x[2*i+1]=z.imag();
  }
  for(int i=0;i<12;i++){
   int l=t-i-1;x[34+i]=l<0?0:(pilot[l]!=0?pilot[l]:d[l]);
  }
  double E=.01;
  for(double u:x)E+=u*u;
  double q=0,a[H],g[H],norm=.01;
  for(int j=0;j<H;j++){
   double r=0;
   if constexpr(bits==0){
     for(int i=0;i<D;i++)r+=W[j][i]*x[i];
   }else{
     constexpr double M=bits%100==8?127.:32767.;
     using Q=std::conditional_t<bits%100==8,int8_t,int16_t>;
     using S=std::conditional_t<bits%100==8,int32_t,int64_t>;
     S acc=0;
     for(int i=0;i<D;i++){
       Q a=std::nearbyint(std::clamp(x[i]*M/4.,-M,M));
       Q b=std::nearbyint(std::clamp(W[j][i]*M*(bits>100?.5:2.),-M,M));
       acc+=S(a)*b;
     }
     r=acc*((bits>100?8.:2.)/(M*M));
   }
   if(!neural){q=r;g[j]=1;norm=E;}
   else{
    a[j]=std::tanh(r);q+=a[j]*v[j];g[j]=v[j]*(1-a[j]*a[j]);
    norm+=g[j]*g[j]*(E-.01)+a[j]*a[j];
   }
  }
  if(!epochs){score[t]=q;d[t]=q>=0?1:-1;}
  double target=pilot[t],step=.5;
  if(recover && t>=4096 && target!=0){
    if(!epochs && t%2048<128 && target!=d[t])bad++;
    if(bad>=24 && (t%2048>=128 || epochs))step=recover==2?.5:.8;
  }
  if(target==0){
   step=.05;
   if(mode==0)continue;
   if(mode==1)target=d[t];
   else{
    if(mode>=3 && std::abs(teacher[t])<.65)continue;
    target=teacher[t]>=0?1:-1;
    if(mode==4 && std::abs(q)<.35)d[t]=target;
   }
  }
  double eta=step*(target-q)/norm;
  for(int j=0;j<H;j++){
   double c=eta*g[j];
   for(int i=0;i<D;i++)W[j][i]+=c*x[i];
   if(neural)v[j]+=eta*a[j];
  }
  if(recover && t>=4096 && t%2048==511 && bad>=24 && target!=0){
    if(epochs<3){
      if(recover==2 && !epochs){
        for(int j=0;j<H;j++){
          v[j]=.5;
          for(int i=0;i<D;i++)W[j][i]=.01*std::sin((j+1)*(i+1)*1.61803398875);
        }
      }
      epochs++;t-=512;
    }
    else epochs=0;
  }
 
  if(t<4096){
    sign=pilot[t];tx[t]=sign;
    if((t+1)%128==0)times[t/128]=ns();
  }else if((t-4096+1)%404==0){
    int b=(t-4096)/404,base=4096+404*b;
    double z[404],enc[404],*out=info+200*b;
    for(int i=0;i<404;i++){
      int j=base+i;
      z[perm[i]]=score[j]*(j==4096?pilot[4095]:score[j-1]);
    }
    fec(1,z,out);
    double prev=1,prev2=1;
    for(int i=0;i<202;i++){
      double a=i<200?out[i]:1;
      enc[2*i]=a*prev*prev2;enc[2*i+1]=a*prev2;
      prev2=prev;prev=a;
    }
    for(int i=0;i<404;i++){sign*=enc[perm[i]];tx[base+i]=sign;}
    times[32+b]=ns();
  }
 }
}
extern "C" void stream(int k,const C*y,const double*p,double*d,double*q,const int*perm,double*info,double*tx,double*times){
 if(k==0)online<1>(20000,1,y,p,p,d,q,perm,info,tx,times);
 else online<2>(20000,1,y,p,p,d,q,perm,info,tx,times);
}

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <complex>
using C=std::complex<double>;
// Output scores before any use of the label at this time. The caller supplies
// zeros for unknown labels, and +/-1 only at known pilot positions.
template<int H,int bits=0,int recover=0> void online(int n,int mode,const C*y,const double*pilot,const double*teacher,double*d,double*score){
 constexpr int D=358;constexpr bool neural=H>1;
 double W[H][D]={},v[H]={},x[D];
 for(int j=0;j<H;j++){v[j]=.5;if(neural)for(int i=0;i<D;i++)W[j][i]=.01*std::sin((j+1)*(i+1)*1.61803398875);}
 int bad=0,epochs=0;
 for(int t=0;t<n;t++){
  if(recover && t>=4096 && t%2048==0 && !epochs) bad=0;
  for(int i=0;i<129;i++){
   int l=t+i-16;C z=(l<0||l>=n)?C(0):y[l];
   x[2*i]=z.real();x[2*i+1]=z.imag();
  }
  for(int i=0;i<100;i++){
   int l=t-i-1;x[258+i]=l<0?0:(pilot[l]!=0?pilot[l]:d[l]);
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
 }
}
extern "C" void teach2(int n,int mode,const C*y,const double*p,const double*teacher,double*d,double*q){
 if(mode<0)online<1>(n,1,y,p,teacher,d,q);
 else online<2>(n,mode,y,p,teacher,d,q);
}
// Signed soft correlation metric on a zero-terminated rate-1/2 (7,5) code.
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

extern "C" void run(int n,int k,const C*y,const double*p,double*d,double*q){
 if(k==0)online<1>(n,1,y,p,p,d,q);
 if(k==1)online<2>(n,1,y,p,p,d,q);
 if(k==8)online<2,8>(n,1,y,p,p,d,q);
 if(k==16)online<2,16>(n,1,y,p,p,d,q);
 if(k==3)online<2,0,true>(n,1,y,p,p,d,q);
 if(k==108)online<2,108>(n,1,y,p,p,d,q);
 if(k==116)online<2,116>(n,1,y,p,p,d,q);
 if(k==5)online<2,0,2>(n,1,y,p,p,d,q);
 if(k==4)online<1,0,true>(n,1,y,p,p,d,q);
}
extern "C" void parity(int N,const double*z,const double*w,double*out){
 for(int b=0;b<N;b++){
  double a[420]={};
  std::fill(a,a+8,1.);
  for(int i=0;i<404;i++)a[i+8]=std::tanh(3*z[404*b+i]);
  for(int i=0;i<200;i++){
   auto t=a+2*i;
   double v=0;
   v+=w[0]*t[10]*t[11];
   v+=w[1]*t[6]*t[7]*t[9];
   v+=w[2]*t[13]*t[14]*t[15];
   v+=w[3]*t[2]*t[3]*t[5]*t[9];
   v+=w[4]*t[4]*t[5]*t[6]*t[8];
   v+=w[5]*t[12]*t[14]*t[16]*t[17];
   v+=w[6]*t[0]*t[1]*t[2]*t[4]*t[9];
   v+=w[7]*t[0]*t[1]*t[3]*t[6]*t[8];
   v+=w[8]*t[2]*t[3]*t[4]*t[7]*t[8];
   v+=w[9]*t[8]*t[9]*t[10]*t[12]*t[13];
   v+=w[10]*t[0]*t[1]*t[2]*t[5]*t[7]*t[8];
   v+=w[11]*t[4]*t[5]*t[7]*t[10]*t[12]*t[13];
   v+=w[12]*t[6]*t[7]*t[8]*t[11]*t[12]*t[13];
   v+=w[13]*t[8]*t[9]*t[10]*t[15]*t[16]*t[17];
   v+=w[14]*t[8]*t[9]*t[11]*t[12]*t[14]*t[15];
   out[200*b+i]=v>=0?1.:-1.;
  }
 }
}

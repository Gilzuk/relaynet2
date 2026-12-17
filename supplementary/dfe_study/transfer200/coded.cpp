#include <cmath>
#include <complex>
using C=std::complex<double>;
// Output scores before any use of the label at this time. The caller supplies
// zeros for unknown labels, and +/-1 only at known pilot positions.
template<int H> void online(int n,int mode,const C*y,const double*pilot,const double*teacher,double*d,double*score){
 constexpr int D=358;constexpr bool neural=H>1;
 double W[H][D]={},v[H]={},x[D];
 for(int j=0;j<H;j++){v[j]=.5;if(neural)for(int i=0;i<D;i++)W[j][i]=.01*std::sin((j+1)*(i+1)*1.61803398875);}
 for(int t=0;t<n;t++){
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
   for(int i=0;i<D;i++)r+=W[j][i]*x[i];
   if(!neural){q=r;g[j]=1;norm=E;}
   else{
    a[j]=std::tanh(r);q+=a[j]*v[j];g[j]=v[j]*(1-a[j]*a[j]);
    norm+=g[j]*g[j]*(E-.01)+a[j]*a[j];
   }
  }
  score[t]=q;d[t]=q>=0?1:-1;
  double target=pilot[t],step=.5;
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

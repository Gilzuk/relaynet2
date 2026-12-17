#include <cmath>
#include <array>
#include <vector>
#include <algorithm>
// State after t is 2*bit(t)+bit(t-1), with bits encoded as +/-1.
extern "C" void estimate(int n,const double* y,const double* h,int lag,double* result) {
 auto g=[](double u){return u/std::sqrt(1+u*u/1.44);};
 auto sq=[](double v){return v*v;};
 double d[4],mean[4][2];
 for(int k=0;k<4;k++){
   double a=h[0]*(2*(k>>1)-1),b=h[1]*(2*(k&1)-1);
   d[k]=sq(y[0]-g(h[0]*(2*(k&1)-1)))+sq(y[1]-g(a+b));
   mean[k][0]=g(a+b-h[2]);mean[k][1]=g(a+b+h[2]);
 }
 std::vector<std::array<unsigned char,4>> back(n);
 for(int t=2;t<n;t++){
   double f[4];
   for(int k=0;k<4;k++){
      int i=2*(k&1);
      double v=d[i]+sq(y[t]-mean[k][0]),w=d[i+1]+sq(y[t]-mean[k][1]);
      f[k]=std::min(v,w);back[t][k]=i+(w<v);
   }
   std::copy(f,f+4,d);
   if(lag>=2 && t==lag){
      int j=std::min_element(d,d+4)-d;
      for(int q=t;q>1;q--)j=back[q][j];
      result[0]=2*(j&1)-1;
   }
   if(lag>=0 && t>=lag+1){
      int j=std::min_element(d,d+4)-d;
      for(int q=t;q>t-lag;q--)j=back[q][j];
      result[t-lag]=2*(j>>1)-1;
   }
 }
 int j=std::min_element(d,d+4)-d;
 for(int t=n-1;t>=1 && (lag<0||t>=n-lag);t--){
    result[t]=2*(j>>1)-1;
    if(t==1)result[0]=2*(j&1)-1;
    else j=back[t][j];
 }
}

"""Generate a standalone specialization of the original C++ receiver."""
from pathlib import Path
import coded as c
s=Path('coded.cpp').read_text()
s=s.replace('template<int H>', 'template<int H,int bits=0,bool recover=false>').replace('for(int t=0;t<n;t++){','''int bad=0,epochs=0;
 for(int t=0;t<n;t++){
  if(recover && t>=4096 && t%2048==0 && !epochs) bad=0;''')
s=s.replace('for(int i=0;i<D;i++)r+=W[j][i]*x[i];','''if constexpr(bits==0){
     for(int i=0;i<D;i++)r+=W[j][i]*x[i];
   }else{
     constexpr double M=bits==8?127.:32767.;
     using Q=std::conditional_t<bits==8,int8_t,int16_t>;
     using S=std::conditional_t<bits==8,int32_t,int64_t>;
     S acc=0;
     for(int i=0;i<D;i++){
       Q a=std::nearbyint(std::clamp(x[i]*M/4.,-M,M));
       Q b=std::nearbyint(std::clamp(W[j][i]*M*2.,-M,M));
       acc+=S(a)*b;
     }
     r=acc*(2./(M*M));
   }''')
s=s.replace('double target=pilot[t],step=.5;', '''double target=pilot[t],step=.5;
  if(recover && t>=4096 && target!=0){
    if(!epochs && t%2048<128 && target!=d[t])bad++;
    if(bad>=24 && (t%2048>=128 || epochs))step=.8;
  }''')
s=s.replace('  }\n }\n}\nextern "C" void teach2','''  }
  if(recover && t>=4096 && t%2048==511 && bad>=24 && target!=0){
    if(epochs<3){epochs++;t-=512;}
    else epochs=0;
  }
 }
}
extern "C" void teach2''')
s='#include <algorithm>\n#include <cstdint>\n'+s
s+="""
extern "C" void run(int n,int k,const C*y,const double*p,double*d,double*q){
 if(k==0)online<1>(n,1,y,p,p,d,q);
 if(k==1)online<2>(n,1,y,p,p,d,q);
 if(k==8)online<2,8>(n,1,y,p,p,d,q);
 if(k==16)online<2,16>(n,1,y,p,p,d,q);
 if(k==3)online<2,0,true>(n,1,y,p,p,d,q);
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
"""
for j,ids in enumerate(c.checks):
 s+='   v+=w[%d]*'%j+'*'.join('t[%d]'%k for k in ids)+';\n'
s+='   out[200*b+i]=v>=0?1.:-1.;\n  }\n }\n}\n'
Path('implementation.cpp').write_text(s)
s=s.replace('bool recover=false','int recover=0').replace('step=.8;', 'step=recover==2?.5:.8;').replace('if(epochs<3){epochs++;t-=512;}', '''if(epochs<3){
      if(recover==2 && !epochs){
        for(int j=0;j<H;j++){
          v[j]=.5;
          for(int i=0;i<D;i++)W[j][i]=.01*std::sin((j+1)*(i+1)*1.61803398875);
        }
      }
      epochs++;t-=512;
    }''').replace(' if(k==4)', ' if(k==5)online<2,0,2>(n,1,y,p,p,d,q);\n if(k==4)')
s=s.replace('score[t]=q;d[t]=q>=0?1:-1;', 'if(!epochs){score[t]=q;d[t]=q>=0?1:-1;}')
Path('implementation.cpp').write_text(s)
s=s.replace('bits==8','bits%100==8').replace('W[j][i]*M*2.', 'W[j][i]*M*(bits>100?.5:2.)').replace('r=acc*(2./','r=acc*((bits>100?8.:2.)/').replace(' if(k==5)',' if(k==108)online<2,108>(n,1,y,p,p,d,q);\n if(k==116)online<2,116>(n,1,y,p,p,d,q);\n if(k==5)')
Path('implementation.cpp').write_text(s)

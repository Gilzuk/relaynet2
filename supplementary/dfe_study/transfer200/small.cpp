#include <immintrin.h>
#include <cmath>
using V=__m512d;
extern "C" V _ZGVeN8v_tanh(V);
template<int H,int D> void count(const double*x,const double*noise,const double*z,const double*W,int*out){
 for(int j=0;j<25;j++){
  auto w=W+j*8*(D+1)*H;
  V a=_mm512_set1_pd(1.),b=a;
  __m512i nr={},nd={};
  for(int i=5;i<19995;i++){
   V h[H]={},q={};
   #pragma GCC unroll 13
   for(int r=0;r<D;r++){
    V t=r<11?_mm512_set1_pd(z[i+r-5]):(r==11?a:b);
    #pragma GCC unroll 12
    for(int k=0;k<H;k++)h[k]=_mm512_fmadd_pd(t,_mm512_loadu_pd(w+8*(H*r+k)),h[k]);
   }
   #pragma GCC unroll 12
   for(int k=0;k<H;k++)q=_mm512_fmadd_pd(H==1?h[k]:_ZGVeN8v_tanh(h[k]),_mm512_loadu_pd(w+8*(D*H+k)),q);
   b=a;a=_mm512_mask_blend_pd(_mm512_cmp_pd_mask(q,_mm512_setzero_pd(),_CMP_GE_OQ),_mm512_set1_pd(-1.),_mm512_set1_pd(1.));
   if(i>=205){
    V y=a*b,s=_mm512_set1_pd(x[i]);
    nr=_mm512_mask_add_epi64(nr,_mm512_cmp_pd_mask(y*s,_mm512_setzero_pd(),_CMP_LT_OQ),nr,_mm512_set1_epi64(1));
    nd=_mm512_mask_add_epi64(nd,_mm512_cmp_pd_mask((y+_mm512_set1_pd(noise[i]))*s,_mm512_setzero_pd(),_CMP_LT_OQ),nd,_mm512_set1_epi64(1));
   }
  }
  for(int k=0;k<8;k++){out[16*j+2*k]=nr[k];out[16*j+2*k+1]=nd[k];}
 }
}
extern "C" void evaluate(int D,int H,const double*x,const double*n,const double*z,const double*w,int*out){
 if(D==11)count<4,11>(x,n,z,w,out);
 else if(H==1)count<1,13>(x,n,z,w,out);
 else if(H==2)count<2,13>(x,n,z,w,out);
 else if(H==4)count<4,13>(x,n,z,w,out);
 else if(H==8)count<8,13>(x,n,z,w,out);
 else count<12,13>(x,n,z,w,out);
}

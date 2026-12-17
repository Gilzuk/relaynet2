#include <immintrin.h>
#include <cmath>
using Vec=__m512d;
extern "C" Vec _ZGVeN8v_tanh(Vec);
static inline Vec signbitpm(Vec v){
 return _mm512_mask_blend_pd(_mm512_cmp_pd_mask(v,_mm512_setzero_pd(),_CMP_GE_OQ),_mm512_set1_pd(-1.),_mm512_set1_pd(1.));
}
extern "C" void packed(int n,const double* x,const double* noise,const double* z,const double* weights, int* out){
 const Vec one=_mm512_set1_pd(1.);
 for(int j=0;j<25;j++){
   const double* w=weights+j*181*8;
   Vec a=one,b=one,c=one,d=one;
   __m512i count[4]={};
   for(int i=5;i<n-5;i++){
     Vec h[12]={},l=_mm512_setzero_pd();
     #pragma GCC unroll 13
     for(int r=0;r<13;r++){
       Vec t=r<11?_mm512_set1_pd(z[i+r-5]):(r==11?c:d);
       l=_mm512_fmadd_pd(r<11?t:(r==11?a:b),_mm512_loadu_pd(w+8*r),l);
       #pragma GCC unroll 12
       for(int k=0;k<12;k++)h[k]=_mm512_fmadd_pd(t,_mm512_loadu_pd(w+8*(13+12*r+k)),h[k]);
     }
     Vec v=_mm512_setzero_pd();
     #pragma GCC unroll 12
     for(int k=0;k<12;k++)v=_mm512_fmadd_pd(_ZGVeN8v_tanh(h[k]),_mm512_loadu_pd(w+8*(169+k)),v);
     b=a;a=signbitpm(l);d=c;c=signbitpm(v);
     if(i>=205){
       Vec u=a*b,f=c*d,e=_mm512_set1_pd(noise[i]),s=_mm512_set1_pd(x[i]);
       Vec vals[4]={u,u+e,f,f+e};
       for(int k=0;k<4;k++) count[k]=_mm512_mask_add_epi64(count[k],_mm512_cmp_pd_mask(vals[k]*s,_mm512_setzero_pd(),_CMP_LT_OQ),count[k],_mm512_set1_epi64(1));
     }
   }
   for(int k=0;k<4;k++)for(int r=0;r<8;r++)out[(j*8+r)*4+k]=count[k][r];
 }
}

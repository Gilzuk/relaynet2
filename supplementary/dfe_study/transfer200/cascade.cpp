#include <immintrin.h>
#include <vector>
using V=__m512d;
extern "C" V _ZGVeN8v_tanh(V);
inline V scalar(double x){return _mm512_set1_pd(x);}
inline V hard(V x){return _mm512_mask_blend_pd(_mm512_cmp_pd_mask(x,scalar(0),_CMP_GE_OQ),scalar(-1),scalar(1));}
// Lane = training run. State is local to a single detector and hop.
void detect(int n,const V* left,const V* right,const double* w,V* ls,V* net){
 for(int i=0;i<5;i++)ls[i]=net[i]=scalar(1);
 for(int i=5;i<n;i++){
   V h[12]={},l=scalar(0);
   #pragma GCC unroll 13
   for(int r=0;r<13;r++){
     V u=r<11?left[i+r-5]:ls[i+10-r],v=r<11?right[i+r-5]:net[i+10-r];
     l=_mm512_fmadd_pd(u,_mm512_loadu_pd(w+8*r),l);
     #pragma GCC unroll 12
     for(int k=0;k<12;k++)h[k]=_mm512_fmadd_pd(v,_mm512_loadu_pd(w+8*(13+12*r+k)),h[k]);
   }
   V q=scalar(0);
   #pragma GCC unroll 12
   for(int k=0;k<12;k++)q=_mm512_fmadd_pd(_ZGVeN8v_tanh(h[k]),_mm512_loadu_pd(w+8*(169+k)),q);
   ls[i]=hard(l); net[i]=hard(q);
 }
}
inline V amp(V x){return x/_mm512_sqrt_pd(scalar(1)+(x/scalar(1.2))*(x/scalar(1.2)));}
void channel(int m,const V* s,const double* h,const double* nr,const double* ni,V* z){
 V a=scalar(0),b=scalar(0),r=scalar(0),q=scalar(0);
 for(int i=0;i<m;i++){
   V v=amp(scalar(h[0])*s[i]+scalar(h[1])*a+scalar(h[2])*b);
   b=a;a=s[i];z[i]=v;
   if(i<20){
      V re=v*scalar(h[3])+scalar(nr[i]),im=v*scalar(h[4])+scalar(ni[i]);
      r+=re*re-im*im;q+=scalar(2)*re*im;
   }
 }
 V c,d;
 for(int k=0;k<8;k++){double phi=.5*__builtin_atan2(q[k],r[k]);c[k]=__builtin_cos(phi);d[k]=__builtin_sin(phi);}
 for(int i=0;i<m;i++) z[i]=(z[i]*scalar(h[3])+scalar(nr[i]))*c+(z[i]*scalar(h[4])+scalar(ni[i]))*d;
}
extern "C" void cascade(int n,const double *x,const double *z,const double *h,const double* nr,const double* ni,const double* weights,int* out){
 int m=n-5;
 V *buf=new V[7*(n+5)]();
 V *src=buf,*al=src+n+5,*an=al+n+5,*zl=an+n+5,*zn=zl+n+5,*bl=zn+n+5,*bn=bl+n+5;
 for(int i=0;i<n;i++)src[i]=scalar(z[i]);
 for(int j=0;j<25;j++){
  const double* w=weights+181*8*j;
  detect(n,src,src,w,al,an);
  channel(m,al+5,h,nr,ni,zl);channel(m,an+5,h,nr,ni,zn);
  detect(m,zl,zn,w,bl,bn);
  for(int k=0;k<2;k++){
   V *a=k?an:al,*b=k?bn:bl,*u=k?zn:zl;
   __m512i count[5]={};
   for(int i=205;i<n-5;i++){
     int t=i-5; V r=a[i]*a[i-1],d=b[t]*b[t-1],s=scalar(x[i]);
     auto e1=_mm512_cmp_pd_mask(r,s,_CMP_NEQ_OQ),e2=_mm512_cmp_pd_mask(r,d,_CMP_NEQ_OQ);
     __mmask8 e[5]={e1,e2,(__mmask8)(e1&e2),_mm512_cmp_pd_mask(d,s,_CMP_NEQ_OQ),_mm512_cmp_pd_mask(hard(u[t])*hard(u[t-1]),s,_CMP_NEQ_OQ)};
     for(int l=0;l<5;l++)count[l]=_mm512_mask_add_epi64(count[l],e[l],count[l],_mm512_set1_epi64(1));
   }
   for(int l=0;l<5;l++)for(int lane=0;lane<8;lane++)out[(j*8+lane)*10+5*k+l]=count[l][lane];
  }
 }
 delete[] buf;
}

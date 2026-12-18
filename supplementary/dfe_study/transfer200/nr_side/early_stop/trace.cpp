#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void trace(const int *bg,const double *in,const int *data,int *out,int *words){
 constexpr int Z=112;
 double L[52*Z]={},R[197][Z]={};
 std::copy(in,in+50*Z,L+2*Z);
 int idx[42][10][Z],deg[42]={};
 for(int i=0;i<42;i++)for(int j=0;j<52;j++)if(bg[i*52+j]>=0){
  int a=deg[i]++;
  for(int z=0;z<Z;z++)idx[i][a][z]=j*Z+(z+bg[i*52+j])%Z;
 }
 for(int it=0;it<8;it++){
  int e=0;
  for(int i=0;i<42;i++){
   for(int z=0;z<Z;z++){
    double m1=INFINITY,m2=INFINITY,t[10];int best=-1,par=0;
    for(int a=0;a<deg[i];a++){
     double x=t[a]=L[idx[i][a][z]]-R[e+a][z];
     par^=x<0; double v=std::abs(x);
     if(v<m1){m2=m1;m1=v;best=a;}else if(v<m2)m2=v;
    }
    for(int a=0;a<deg[i];a++){
     double x=.75*(a==best?m2:m1);
     if(par^(t[a]<0))x=-x;
     R[e+a][z]=x;L[idx[i][a][z]]=t[a]+x;
    }
   }
   e+=deg[i];
  }
  int bad=0,err=0,flip=0,low=0;unsigned crc=0;
  for(int i=0;i<42;i++)for(int z=0;z<Z;z++){
   int s=0;for(int a=0;a<deg[i];a++)s^=L[idx[i][a][z]]<0;bad+=s;
  }
  for(int i=0;i<1048;i++){
   int b=L[i]<0; words[1048*it+i]=b;
   if(i<1032)err+=b!=data[i];
   if(it)flip+=b!=words[1048*(it-1)+i];
   low+=std::abs(L[i])<1.;
   unsigned fb=(crc>>15)^b;crc=((crc<<1)&65535)^(fb?0x1021:0);
  }
  for(int v:{bad,err,flip,low,int(crc==0)})*out++=v;
 }
}

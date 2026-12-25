#include <cmath>
#include <algorithm>
#include <vector>
// Trellis whose odd branch table (2^(L-1) free numbers) has a Gaussian posterior (m, C). Every released decision (and, from k0 on, every
// pilot) is one noisy look at one entry: a Kalman update. R: assumed noise variance; q: drift added to the diagonal per symbol.
// Entry of history j (newest symbol in bit 0): h = j if its oldest bit is 1, else ~j with a minus sign.
extern "C" void kalman(int n,int P,int L,int lag,int k0,const double*z,const double*s,const double*m0,const double*C0,double R,double q,int freeze,double*d,double*mout,double*Cout){
 const int J=1<<L,S=J>>1,M=J-1; std::vector<double> m(m0,m0+S),C(C0,C0+S*S),mu(J),cost(S,1e30),f(S),g(S); std::vector<unsigned> path(S,0),p(S);
 auto fill=[&]{for(int h=0;h<S;h++){mu[h|S]=m[h];mu[M^(h|S)]=-m[h];}}; fill();
 auto upd=[&](int j,double y){int h;if(j&S)h=j&(S-1);else{h=(M^j)&(S-1);y=-y;}
  if(q>0)for(int i=0;i<S;i++)C[i*S+i]+=q;
  double v=C[h*S+h]+R,e=(y-m[h])/v;for(int i=0;i<S;i++)g[i]=C[i*S+h];
  for(int i=0;i<S;i++){m[i]+=g[i]*e;double a=g[i]/v;for(int k=0;k<S;k++)C[i*S+k]-=a*g[k];} fill();};
 unsigned h=0; for(int k=0;k<P;k++){h=(h<<1)|(s[k]>0);d[k]=s[k];if(k>=L-1&&k>=k0)upd(h&M,z[k]);}
 if(mout){std::copy(m.begin(),m.end(),mout);std::copy(C.begin(),C.end(),Cout);}
 cost[h&(S-1)]=0;path[h&(S-1)]=h;
 for(int t=P;t<n;t++){
  for(int x=0;x<S;x++){int a=x>>1,b=a|(S>>1);double e=z[t]-mu[x],w=z[t]-mu[x|S],u=cost[a]+e*e,v=cost[b]+w*w;
   if(v<u){f[x]=v;p[x]=(path[b]<<1)|(x&1);}else{f[x]=u;p[x]=(path[a]<<1)|(x&1);}}
  cost.swap(f);path.swap(p);int best=std::min_element(cost.begin(),cost.end())-cost.begin(),i=t-lag;
  if(i>=P){d[i]=(path[best]>>lag)&1?1:-1;if(!freeze){int j=0;for(int l=L-1;l>=0;l--)j=2*j+(d[i-l]>0);upd(j,z[i]);}}
  if(t==n-1)for(int l=0;l<lag&&t-l>=P;l++)d[t-l]=(path[best]>>l)&1?1:-1;
 }
}

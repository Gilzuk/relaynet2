#include <cmath>
#include <algorithm>
#include <vector>
typedef std::vector<double> V;
// M1 trellis, also recording the table in use when sample t is scored. mt is n x 2^L. pr[k]: pilot residual.
extern "C" void trellis_rec(int n,int P,int L,int lag,const double*z,const double*s,const double*mu0,double step,double*d,double*mt,double*pr){
 const int J=1<<L,S=J>>1,M=J-1; V mu(mu0,mu0+J),cost(S,1e30),f(S); std::vector<unsigned> path(S,0),p(S);
 auto upd=[&](int j,double y){mu[j]+=step*(y-mu[j]);mu[M^j]=-mu[j];};
 unsigned h=0;
 for(int k=0;k<P;k++){h=(h<<1)|(s[k]>0);d[k]=s[k];pr[k]=0;std::copy(mu.begin(),mu.end(),mt+(long)k*J);if(k>=L-1){int j=h&M;pr[k]=z[k]-mu[j];upd(j,z[k]);}}
 cost[h&(S-1)]=0;path[h&(S-1)]=h;
 for(int t=P;t<n;t++){
  std::copy(mu.begin(),mu.end(),mt+(long)t*J);
  for(int q=0;q<S;q++){int a=q>>1,b=a|(S>>1);double e=z[t]-mu[q],g=z[t]-mu[q|S],u=cost[a]+e*e,v=cost[b]+g*g;
   if(v<u){f[q]=v;p[q]=(path[b]<<1)|(q&1);}else{f[q]=u;p[q]=(path[a]<<1)|(q&1);}}
  cost.swap(f);path.swap(p);int best=std::min_element(cost.begin(),cost.end())-cost.begin(),i=t-lag;
  if(i>=P){d[i]=(path[best]>>lag)&1?1:-1;int j=0;for(int l=L-1;l>=0;l--)j=2*j+(d[i-l]>0);upd(j,z[i]);}
  if(t==n-1)for(int l=0;l<lag&&t-l>=P;l++)d[t-l]=(path[best]>>l)&1?1:-1;
 }
}
// Linear or Volterra DFE. x = 11 samples + F decisions; then nm cubic monomials x[a]x[b]x[c]. NLMS on all weights.
extern "C" void vdfe(int n,int P,int F,const double*z,const double*s,const double*w0,int nm,const int*id,double step,double*d,double*q){
 const int D=11+F,A=D+nm; V w(w0,w0+A),x(A);
 for(int k=0;k<n;k++){
  for(int r=0;r<11;r++){int i=k+r-5;x[r]=(i>=0&&i<n)?z[i]:0;}
  for(int r=0;r<F;r++)x[11+r]=k-1-r>=0?d[k-1-r]:1;
  for(int m=0;m<nm;m++)x[D+m]=x[id[3*m]]*x[id[3*m+1]]*x[id[3*m+2]];
  double o=0,E=.01;for(int r=0;r<A;r++){o+=w[r]*x[r];E+=x[r]*x[r];}
  q[k]=o;d[k]=k<P?s[k]:(o>=0?1:-1);
  if(step>0){double g=step*(d[k]-o)/E;for(int r=0;r<A;r++)w[r]+=g*x[r];}
 }
}
// Viterbi on supplied branch costs c (m x 2^L), resumable: cost and path carry the state. Emits d[t0+i-lag].
extern "C" void viterbi_chunk(int m,int L,int lag,int t0,int first,int last,const double*c,double*cost,unsigned*path,double*d){
 const int S=1<<(L-1);V f(S);std::vector<unsigned> p(S);
 for(int i=0;i<m;i++){const double*a=c+(long)i*2*S;int t=t0+i;
  for(int q=0;q<S;q++){int x=q>>1,y=x|(S>>1);double u=cost[x]+a[q],v=cost[y]+a[q|S];
   if(v<u){f[q]=v;p[q]=(path[y]<<1)|(q&1);}else{f[q]=u;p[q]=(path[x]<<1)|(q&1);}}
  std::copy(f.begin(),f.end(),cost);std::copy(p.begin(),p.end(),path);
  int b=std::min_element(cost,cost+S)-cost;
  if(t-lag>=first)d[t-lag]=(path[b]>>lag)&1?1:-1;
  if(t==last)for(int l=0;l<lag&&t-l>=first;l++)d[t-l]=(path[b]>>l)&1?1:-1;
 }
}
// Equalizer BCJR. lp: m x 2^L log-likelihoods; La: prior LLR log p(+1)/p(-1); out: posterior LLR.
extern "C" void bcjr_eq(int m,int L,int start,const double*lp,const double*La,double*out){
 const int S=1<<(L-1),J=2*S;V a((long)(m+1)*S,0.),b(S,1.),nb(S),g((long)m*J);
 a[start]=1;
 for(int t=0;t<m;t++){const double*l=lp+(long)t*J;double M=*std::max_element(l,l+J),p1=1/(1+std::exp(-La[t]));double s=0;
  for(int j=0;j<J;j++)g[(long)t*J+j]=std::exp(std::max(l[j]-M,-300.))*((j&1)?p1:1-p1);
  double*A=&a[(long)t*S],*B=A+S;
  for(int q=0;q<S;q++){int x=q>>1;B[q]=A[x]*g[(long)t*J+q]+A[x|(S>>1)]*g[(long)t*J+(q|S)];s+=B[q];}
  if(!(s>0)){for(int q=0;q<S;q++)B[q]=1./S;}else for(int q=0;q<S;q++)B[q]/=s;
 }
 for(int t=m-1;t>=0;t--){double p[2]={1e-300,1e-300},s=0;const double*A=&a[(long)t*S];std::fill(nb.begin(),nb.end(),0.);
  for(int q=0;q<S;q++)for(int h=0;h<2;h++){int x=(q>>1)|(h*(S>>1)),j=q|(h*S);double v=g[(long)t*J+j]*b[q];p[q&1]+=A[x]*v;nb[x]+=v;}
  out[t]=std::log(p[1])-std::log(p[0]);
  for(double v:nb)s+=v;for(int q=0;q<S;q++)b[q]=s>0?nb[q]/s:1.;
 }
}
// Terminated rate-1/2 code, K=7 (133,171). Lc: LLR of 2M coded bits. Lu: info posterior LLR (M). Le: coded-bit extrinsic.
static inline int par(unsigned v){return __builtin_parity(v);}
extern "C" void bcjr_dec(int M,const double*Lc,double*Lu,double*Le){
 const int S=64;const unsigned G[2]={0133,0171};V a((long)(M+1)*S,0.),b(S,0.),nb(S);a[0]=1;b[0]=1;
 static int nx[64][2],o[64][2];static bool init=false;
 if(!init){for(int s=0;s<S;s++)for(int u=0;u<2;u++){unsigned r=(u<<6)|s;nx[s][u]=r>>1;o[s][u]=2*par(r&G[0])+par(r&G[1]);}init=true;}
 V g((long)M*4);
 for(int t=0;t<M;t++){double p=1/(1+std::exp(-Lc[2*t])),q=1/(1+std::exp(-Lc[2*t+1]));
  p=std::min(std::max(p,1e-12),1-1e-12);q=std::min(std::max(q,1e-12),1-1e-12);
  double*h=&g[4L*t];h[0]=(1-p)*(1-q);h[1]=(1-p)*q;h[2]=p*(1-q);h[3]=p*q;
  double*A=&a[(long)t*S],*B=A+S,s=0;for(int x=0;x<S;x++)if(A[x]>0)for(int u=0;u<2;u++)B[nx[x][u]]+=A[x]*h[o[x][u]];
  for(int x=0;x<S;x++)s+=B[x];for(int x=0;x<S;x++)B[x]/=s;}
 for(int t=M-1;t>=0;t--){double p[2]={1e-300,1e-300},c[2][2]={{1e-300,1e-300},{1e-300,1e-300}},s=0;const double*A=&a[(long)t*S],*h=&g[4L*t];
  std::fill(nb.begin(),nb.end(),0.);
  for(int x=0;x<S;x++)for(int u=0;u<2;u++){double v=h[o[x][u]]*b[nx[x][u]];nb[x]+=v;double w=A[x]*v;p[u]+=w;c[0][o[x][u]>>1]+=w;c[1][o[x][u]&1]+=w;}
  Lu[t]=std::log(p[1])-std::log(p[0]);for(int i=0;i<2;i++)Le[2*t+i]=std::log(c[i][1])-std::log(c[i][0])-Lc[2*t+i];
  for(double v:nb)s+=v;for(int x=0;x<S;x++)b[x]=nb[x]/s;}
}

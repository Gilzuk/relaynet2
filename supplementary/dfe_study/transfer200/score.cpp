#include <cmath>
extern "C" void score(int n,const double* X,const double* w,double* ls,double* net){
    const double* U=w+13;
    const double* V=U+156;
    for(int i=5;i<n;i++){
        double h[12]={},z=0;
        for(int j=0;j<13;j++){
            double a=j<11?X[11*i+j]:net[i+10-j];
            z+=w[j]*(j<11?a:ls[i+10-j]);
            for(int k=0;k<12;k++) h[k]+=U[12*j+k]*a;
        }
        ls[i]=z>=0?1:-1;
        double v=0;
        for(int k=0;k<12;k++) v+=V[k]*std::tanh(h[k]);
        net[i]=v>=0?1:-1;
    }
}

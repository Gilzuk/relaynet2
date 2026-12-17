// Feedback with all L-1 postcursors and fixed damped coefficients.
extern "C" void full(int n,int count,const double* c,const double* beta,double* out){
    for(int i=0;i<n;i++){
        double v=c[11*i+5];
        for(int j=0;j<count && j<i;j++) v-=beta[j]*out[i-j-1];
        out[i]=v>=0?1:-1;
    }
}

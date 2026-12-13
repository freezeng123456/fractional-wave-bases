#include <fenv.h>
#include <float.h>
#include <math.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || FLT_EVAL_METHOD != 0
#error "binary64 required"
#endif

int taylor79(int m,int n,const double *restrict h,const double *restrict b,
              const double *restrict c,double *restrict v) {
    volatile double d=DBL_MIN;
    if (fegetround()!=FE_TONEAREST || d*0.5==0. || d*0.5*2.!=d) return -1;
    for(int i=0;i<n;i++) {
        double y=(2*h[i])*c[i], p=b[i];
        if(!i) {
            v[0]=(1.-p)*y;
            for(int j=1;j<m;j++) v[j]=p*v[j-1];
        } else {
            double *x=v-m;
            v[0]=fma(-p,x[0],(1.-p)*y);
            for(int j=1;j<m;j++)
                v[j]=fma(p,v[j-1]-x[j],x[j-1]);
        }
        v+=m;
    }
    return 0;
}

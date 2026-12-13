/* Causal filters for ordered, positive, grouped replacement halfsteps.
   Product differences are fused to reduce cancellation on short prefixes.
   This kernel constructs a candidate. march79.check verifies the output. */
#include <math.h>
#include <float.h>
#include <fenv.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || FLT_EVAL_METHOD != 0
#error "binary64 required"
#endif

int coeff80(int M, int N,
            const double *h, const double *p, const double *c,
            double *restrict out) {
    volatile double tiny = DBL_MIN;
    if (fegetround()!=FE_TONEAREST || tiny*0.5*2.!=tiny ||
        M<1 || M>512 || N<1 || N>256) return -1;
    double y[256], q[256];
    for(int j=0;j<N;++j) y[j]=(2.*h[j])*c[j];
    for(int i=0;i<M;++i) {
        if(i==0 || p[i]!=p[i-1])
            for(int j=0;j<N;++j) q[j]=(h[j]-p[i])/(h[j]+p[i]);
        double d=0.;
        for(int j=0;j<N;++j) {
            const double a=y[j], s=a+d;
            y[j]=fma(q[j],s,d);
            d=fma(-q[j],s,a);
            *out++=d;
        }
    }
    return 0;
}

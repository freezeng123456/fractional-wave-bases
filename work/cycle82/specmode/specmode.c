/* Physical-coordinate midpoint march. Inputs and outputs are column-major. */
#include <float.h>
#include <fenv.h>
#include <math.h>
#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || DBL_MIN_EXP != -1021 || FLT_EVAL_METHOD != 0
#error "requires binary64"
#endif
#ifdef __FAST_MATH__
#error "unsafe for certification"
#endif

int specmode82(int n, int N, const double *f, const double *h, const double *lam,
               double *restrict u, double *restrict v) {
    volatile double tiny=DBL_MIN;
    if (fegetround()!=FE_TONEAREST || tiny*.5*2.!=tiny) return 1;
    for (int i=0;i<N;i++)
        if (!(h[i]>=0x1p-14 && h[i]<=0x1p-3)) return 2;
    for (int k=0;k<n;k++)
        if (!(lam[k]>=1. && lam[k]<=0x1p29)) return 3;
    int bad=0;
    for (int i=0;i<N;i++) {
        const double t=h[i], tt=t*t;
        const int j=i*n;
        /* The first step takes zero initial conditions. */
        for (int k=0;k<n;k++) {
            const double L=lam[k], F=f[j+k];
            bad |= !(fabs(F)<=0x1p12);
            const double z=1./fma(tt,L,1.);
            const double a=fma(2.,z,-1.), b=(2.*t)*z;
            const double c=L*b, d=t*b;
            const double U=i ? u[j-n+k] : 0., V=i ? v[j-n+k] : 0.;
            u[j+k]=fma(d,F,fma(b,V,a*U));
            v[j+k]=fma(b,F,fma(-c,U,a*V));
        }
    }
    return bad ? 4 : 0;
}

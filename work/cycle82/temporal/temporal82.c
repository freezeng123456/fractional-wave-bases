/* Zero-start, forced midpoint rotations in (omega u, v).  See TEMPORAL.md. */
#include <float.h>
#include <fenv.h>
#include <math.h>
#include <stddef.h>
#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || DBL_MIN_EXP != -1021 || FLT_EVAL_METHOD != 0
#error "requires binary64"
#endif
#ifdef __FAST_MATH__
#error "no fast-math"
#endif
typedef struct { double h,l; } dd;

/* Knuth TwoSum.  The represented value is unchanged, even with cancellation. */
static inline dd pair(double x, double y) {
    double s=x+y, z=s-x;
    return (dd){s,(x-(s-z))+(y-z)};
}
static inline dd reald(double x) { return (dd){x,0.}; }
static inline dd twice(dd x) { return (dd){x.h+x.h,x.l+x.l}; }
static inline dd minus(dd x) { return (dd){-x.h,-x.l}; }
static inline dd add(dd x, dd y) {
    dd s=pair(x.h,y.h);
    return pair(s.h,s.l+(x.l+y.l));
}
static inline dd mul(dd x, dd y) {
    double p=x.h*y.h;
    double e=fma(x.h,y.h,-p);
    return pair(p,fma(x.h,y.l,fma(x.l,y.h,e)));
}
static inline dd inv(dd x) {
    double q=1./x.h;
    double e=fma(-x.h,q,1.);
    return pair(q,fma(-x.l,q,e)/x.h);
}

int rotate82(int n,int k,int r,const double *h,const double *w,const double *c,
             double *restrict u,double *restrict v) {
    volatile double tiny=DBL_MIN;
    if (fegetround()!=FE_TONEAREST || tiny*.5*2.!=tiny) return 1;
    for(int i=0;i<n;i++) {
        if (!(h[i]>=0x1p-14 && h[i]<=0x1p-3)) return 2;
        for(int j=0;j<r;j++) {
            double t=fabs(c[j*n+i]);
            if (!(t==0. || (t>=0x1p-392 && t<=1.))) return 3;
        }
    }
    for(int m=0;m<k;m++) {
        /* If the exact sum was legal neither word can exceed 2^70. */
        if (!(fabs(w[2*m])<=0x1p70 && fabs(w[2*m+1])<=0x1p70)) return 4;
        dd om=pair(w[2*m],w[2*m+1]);
        if (!(om.h>=1. && om.h<=0x1p15)) return 4;
        dd iw=inv(om), x[4]={{0.,0.}}, y[4]={{0.,0.}};
        for(int i=0;i<n;i++) {
            dd H=reald(h[i]), t=mul(H,om), z=inv(add(reald(1.),mul(t,t)));
            dd a=add(twice(z),reald(-1.)), b=twice(mul(t,z));
            dd p=mul(H,b), q=twice(mul(H,z));
            for(int j=0;j<r;j++) {
                dd f=reald(c[j*n+i]);
                dd X=add(add(mul(a,x[j]),mul(b,y[j])),mul(p,f));
                dd Y=add(add(mul(a,y[j]),mul(minus(b),x[j])),mul(q,f));
                x[j]=X;
                y[j]=Y;
                int idx=(j*k+m)*n+i;
                u[idx]=mul(iw,X).h;
                v[idx]=Y.h;
            }
        }
    }
    return 0;
}

/* One sparse pass for all weighted-prefix wave certificates. See DIRECT.md.
   A stored row has at most five entries, packed binary64 CSR.
   The Python wrapper validates indices, shapes and the immutable matrix. */
#include <math.h>
#include <float.h>
#include <fenv.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "requires IEEE binary64 evaluation"
#endif

static inline int ieee_mode(void) {
    volatile double tiny = DBL_MIN;
    volatile double half = 0.5*tiny;
    return fegetround() == FE_TONEAREST && half + half == tiny;
}

/* Inputs U,V in column-major layout. Scratch stores the last A*u column.
   A refusal is +inf. Otherwise the result bounds the maximum prefix ratio. */
double primary81(int n, int N, const int32_t *ptr, const int32_t *idx, const double *a,
               const double *B, const double *h, const double *c,
               const double *U, const double *V, double *scratch) {
    if (!ieee_mode()) return INFINITY;
    const double eps=0x1p-53, pad=1.0+0x1p-34;
    double b2=0, e2=0, cum=0, D2=0, L2=0, worst=0, up=0, vp=0, pp=0;
    int bzero=1, leading=1;
    memset(scratch, 0, (size_t)n*sizeof(double));
    for (int i=0; i<n; ++i) {
        if (!(fabs(B[i])<=1. && fabs(B[i+n])<=1.)) return INFINITY;
        bzero &= B[i]==0. && B[i+n]==0.;
        b2=fma(B[i],B[i],b2);
        e2=fma(B[i+n],B[i+n],e2);
    }
    const double bn=sqrt(b2), en=sqrt(e2);
    for (int j=0; j<N; ++j) {
        const double t=h[j], z=c[j], w2=c[j+N];
        if (!(0x1p-20<=t && t<=16 && fabs(z)<=1. && fabs(w2)<=1.)) return INFINITY;
        const double *u=U+(size_t)j*n, *v=V+(size_t)j*n;
        if (leading && ((z==0. && w2==0.) || bzero)) {
            for (int i=0;i<n;++i)
                if (u[i]!=0. || v[i]!=0.) return INFINITY;
            continue;
        }
        leading=0;
        double u2=0, v2=0, p2=0, ua=0, ru2=0, rv2=0;
        const double force=(-2.*t)*z, force2=(-2.*t)*w2;
        for (int i=0;i<n;++i) {
            const double x=u[i], y=v[i], x0=j ? u[i-n] : 0., y0=j ? v[i-n] : 0.;
            if (!(fabs(x)<=0x1p160 && fabs(y)<=0x1p160)) return INFINITY;
            double ax=0, p=0;
            for (int k=ptr[i];k<ptr[i+1];++k) {
                const double w=a[k], q=u[idx[k]];
                ax=fma(w,q,ax);
                p=fma(fabs(w),fabs(q),p);
            }
            const double ru=fma(-t,y+y0,x-x0);
            const double rv=fma(t,ax+scratch[i],fma(force,B[i],fma(force2,B[i+n],y-y0)));
            scratch[i]=ax;
            u2=fma(x,x,u2);
            v2=fma(y,y,v2);
            p2=fma(p,p,p2);
            ua=fma(ax,x,ua);
            ru2=fma(ru,ru,ru2);
            rv2=fma(rv,rv,rv2);
        }
        const double un=sqrt(u2), vn=sqrt(v2), pn=sqrt(p2);
        const double local=sqrt(ru2/(t*t)+rv2)+eps*(
              3.*(un+up)/t+8.*(vn+vp)+8.*t*(pn+pp)+16.*t*(fabs(z)*bn+fabs(w2)*en))+0x1p-380;
        const double energy=(v2+ua)-(2.*(n+16)*eps*(v2+un*pn)+0x1p-800);
        up=un; vp=vn; pp=pn;
        cum+=local;
        D2=fma(t,cum*cum,D2);
        if (energy>0.) L2=fma(t,energy,L2);
        if (!(L2>0.)) return INFINITY;
        const double ratio=pad*(sqrt(D2)/sqrt(L2));
        if (!(ratio<1.)) return INFINITY;
        if (ratio>worst) worst=ratio;
    }
    return pad*worst/(1.-worst);
}

/* Optional compensated residual of the midpoint equation for a retry.
   The final answer is subjected to primary81 again. No accuracy assumptions
   on this correction routine or on the linear solver enter the certificate. */
static inline void add(double *hi, double *lo, double x) {
    const double s=*hi+x, v=s-*hi;
    *lo += (*hi-(s-v))+(x-v);
    *hi=s;
}

static inline void add2(double *hi,double *lo,double a,double b) {
    const double p=a*b;
    add(hi,lo,p);
    *lo += fma(a,b,-p);
}

/* Accumulate both leading and first-order product tails of a*b*c*d. */
static inline void add4(double *hi,double *lo,double a,double b,double c,double d) {
    const double p=a*b, q=c*d;
    add2(hi,lo,p,q);
    *lo += fma(a,b,-p)*q+fma(c,d,-q)*p;
}

void correct81(int n, const int32_t *ptr, const int32_t *idx, const double *a,
               const double *B, double h, double c, double c2, const double *u, const double *v,
               const double *p, double *r) {
    for (int i=0; i<n; ++i) {
        double hi=u[i], lo=0;
        add(&hi,&lo,-p[i]);
        add2(&hi,&lo,h,v[i]);
        add4(&hi,&lo,h,h,c,B[i]);
        add4(&hi,&lo,h,h,c2,B[i+n]);
        for (int k=ptr[i]; k<ptr[i+1]; ++k)
            add4(&hi,&lo,-h,h,a[k],p[idx[k]]);
        r[i]=(hi+lo)/(h*h);
    }
}

/* Untrusted generation. Both sources enter one combined right-hand side.
   The candidate is always checked independently after assembly. */
void advance81(int n, int N, int j, const double *B, const double *h,
               const double *c, double *U, double *V, double *rhs,
               const double *p, const double *z) {
    double *u=U+(size_t)j*n, *v=V+(size_t)j*n;
    const double ih=2./h[j];
    const double inext=(j+1<N) ? 1./(h[j+1]*h[j+1]) : 0.;
    for (int i=0;i<n;++i) {
        const double x=j ? u[i-n] : 0., y=j ? v[i-n] : 0.;
        const double q=p[i];
        if (z) {
            double d=q,lo=0.;
            add(&d,&lo,-x);
            u[i]=(2.*q-x)+2.*z[i];
            v[i]=fma(ih,lo+z[i],fma(ih,d,-y));
        } else {
            u[i]=2.*q-x;
            v[i]=fma(ih,q-x,-y);
        }
        if (j+1<N) {
            const double f=fma(c[j+1],B[i],c[j+1+N]*B[i+n]);
            rhs[i]=fma(inext,fma(h[j+1],v[i],u[i]),f);
        }
    }
}

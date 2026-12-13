/* Independent fallback for the common direct81 prefix check.
   See DIRECT.md for the arithmetic model and proof. The iteration only
   proposes a vector. All its benefits are checked independently at exit. */
#include <float.h>
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "IEEE binary64 required"
#endif

#define EPS 0x1p-53
#define A_MAX 0x1p28
#define DOT_GUARD 0x1p-37
#define PAD (1.+0x1p-27)

typedef struct { double hi,lo; } acc;
static inline void add_scalar(acc *p, double y) {
    const double s=p->hi+y, a=s-p->hi;
    p->lo+=(p->hi-(s-a))+(y-a);
    p->hi=s;
}
static inline void add_two(acc *p, double x, double y) {
    const double t=x*y;
    add_scalar(p,t);
    p->lo+=fma(x,y,-t);
}
static inline void add_three(acc *p, double x, double y, double z) {
    const double t=x*y;
    add_two(p,t,z);
    p->lo+=fma(x,y,-t)*z;
}

static inline double dot_row(int i, const int32_t *ptr, const int32_t *idx,
                             const double *a, const double *x) {
    double z=0.;
    for(int k=ptr[i];k<ptr[i+1];++k) z=fma(a[k],x[idx[k]],z);
    return z;
}

/* Steepest descent for ||rv-h A q||^2 + q' A q. No trust in the iteration.
   Return min(unprojected, checked projected), both including ||ru/h||^2.
   Both need the common allowance for the residual construction error. */
static double improve(int n, const int32_t *ptr, const int32_t *idx, const double *a,
                      double h, double ru2, double rv2, double *rv, int iterations) {
    const double simple=sqrt(ru2+rv2);
    if(!iterations || rv2==0.) return simple;
    double *q=rv+n, *z=q+n, *az=z+n;
    for(int i=0;i<n;++i) { q[i]=0.; z[i]=rv[i]; }
    for(int j=0;j<iterations;++j) {
        double za=0., aa=0.;
        for(int i=0;i<n;++i) {
            az[i]=dot_row(i,ptr,idx,a,z);
            za=fma(z[i],az[i],za);
            aa=fma(az[i],az[i],aa);
        }
        if(!(za>0. && aa>0.)) break;
        const double alpha=h*za/(za+h*h*aa);
        for(int i=0;i<n;++i) {
            q[i]=fma(alpha,z[i],q[i]);
            z[i]=fma(-alpha,fma(h,az[i],z[i]/h),z[i]);
        }
    }
    for(int i=0;i<n;++i) if(!(fabs(q[i])<=0x1p220)) return simple;
    double qa=0., qq=0., rr=0.;
    for(int i=0;i<n;++i) {
        const double aq=dot_row(i,ptr,idx,a,q);
        const double r=fma(-h,aq,rv[i]);
        qa=fma(q[i],aq,qa);
        qq=fma(q[i],q[i],qq);
        rr=fma(r,r,rr);
    }
    const double bound=qa+DOT_GUARD*A_MAX*qq+0x1p-700;
    if(!(bound>=0.)) return simple;
    const double candidate=sqrt(ru2+rr+bound)+
                       16.*EPS*(sqrt(rv2)+h*A_MAX*sqrt(qq));
    return candidate<simple ? candidate : simple;
}

double sharper81(int n,int N,const int32_t *ptr,const int32_t *idx,const double *a,
                 const double *B,const double *h,const double *c,const double *U,
                 const double *V,double *scratch,int iterations) {
    volatile double tiny=DBL_MIN;
    if(fegetround()!=FE_TONEAREST || tiny*0.5*2.!=tiny) return INFINITY;
    if(n<1 || n>8192 || N<1 || N>256 || iterations<0 || iterations>32)
        return INFINITY;
    double b2=0., e2=0., bm=0., cum=0., D2=0., L2=0., worst=0.;
    int leading=1;
    for(int i=0;i<n;++i) {
        if(!(fabs(B[i])<=1. && fabs(B[i+n])<=1.)) return INFINITY;
        bm=fmax(bm,fmax(fabs(B[i]),fabs(B[i+n])));
        b2=fma(B[i],B[i],b2);
        e2=fma(B[i+n],B[i+n],e2);
    }
    const double bn=sqrt(b2), en=sqrt(e2);
    for(int j=0;j<N;++j) {
        const double t=h[j], z=c[j], w2=c[j+N];
        if(!(0x1p-20<=t && t<=16. && fabs(z)<=1. && fabs(w2)<=1.)) return INFINITY;
        const double *u=U+(size_t)j*n, *v=V+(size_t)j*n;
        if(leading && ((z==0. && w2==0.) || bm==0.)) {
            for(int i=0;i<n;++i) if(u[i]!=0. || v[i]!=0.) return INFINITY;
            continue;
        }
        leading=0;
        double um=0., vm=0., uu=0., vv=0., ua=0., ru2=0., rv2=0.;
        for(int i=0;i<n;++i)
            if(!(fabs(u[i])<=0x1p160 && fabs(v[i])<=0x1p160)) return INFINITY;
        for(int i=0;i<n;++i) {
            const double x=u[i], y=v[i], xp=j ? u[i-n] : 0., yp=j ? v[i-n] : 0.;
            um=fmax(um,fabs(x)+fabs(xp));
            vm=fmax(vm,fabs(y)+fabs(yp));
            acc ru={x,0.}, rv={y,0.};
            add_scalar(&ru,-xp);
            add_two(&ru,-t,y);
            add_two(&ru,-t,yp);
            add_scalar(&rv,-yp);
            add_three(&rv,-2.*t,z,B[i]);
            add_three(&rv,-2.*t,w2,B[i+n]);
            double au=0.;
            for(int k=ptr[i];k<ptr[i+1];++k) {
                const int l=idx[k];
                const double w=a[k];
                au=fma(w,u[l],au);
                add_three(&rv,w,u[l],t);
                if(j) add_three(&rv,w,u[l-n],t);
            }
            const double du=(ru.hi+ru.lo)/t, dv=rv.hi+rv.lo;
            scratch[i]=dv;
            ru2=fma(du,du,ru2);
            rv2=fma(dv,dv,rv2);
            uu=fma(x,x,uu);
            vv=fma(y,y,vv);
            ua=fma(x,au,ua);
        }
        const double scale=vm+um/t+t*(A_MAX*um+2.*(fabs(z)+fabs(w2))*bm);
        const double local=improve(n,ptr,idx,a,t,ru2,rv2,scratch,iterations)+
                 16.*EPS*sqrt(ru2+rv2)+0x1p25*EPS*EPS*scale+
                 8.*EPS*t*(fabs(z)*bn+fabs(w2)*en)+0x1p-380;
        const double energy=(ua+vv)-(DOT_GUARD*(A_MAX*uu+vv)+0x1p-700);
        cum+=local;
        D2=fma(t,cum*cum,D2);
        if(energy>0.) L2=fma(t,energy,L2);
        if(!(L2>0.)) return INFINITY;
        const double ratio=PAD*(sqrt(D2)/sqrt(L2));
        if(!(ratio<1.)) return INFINITY;
        if(ratio>worst) worst=ratio;
    }
    return PAD*worst/(1.-worst);
}

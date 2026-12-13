/* Compensated rotations of two complex starting amplitudes. See FAST.md. */
#include <float.h>
#include <fenv.h>
#include <math.h>
#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "requires binary64"
#endif
typedef struct {double h,l;} dd;
typedef struct {dd r,i;} cdd;

static inline dd two(double a,double b) {
    double s=a+b, t=s-a;
    return (dd){s,(a-(s-t))+(b-t)};
}
static inline dd neg(dd a) {return (dd){-a.h,-a.l};}
static inline dd dot(dd a,dd b,dd c,dd d) {
    double p=a.h*b.h, q=c.h*d.h;
    dd x=two(p,q);
    double l=x.l+fma(a.h,b.h,-p);
    l+=fma(c.h,d.h,-q);
    l=fma(a.l,b.h,l);
    l=fma(a.h,b.l,l);
    l=fma(c.l,d.h,l);
    l=fma(c.h,d.l,l);
    return two(x.h,l);
}
static inline cdd mul(cdd a,cdd b) {
    return (cdd){dot(a.r,b.r,neg(a.i),b.i),dot(a.r,b.i,a.i,b.r)};
}
static inline cdd readz(const double *p) {
    return (cdd){two(p[0],p[1]),two(p[2],p[3])};
}

int fastsites84(int m,const double *seeds,double *head,double *tail) {
    volatile double tiny=DBL_MIN;
    if(fegetround()!=FE_TONEAREST || tiny*.5*2.!=tiny || m<1 || m>256) return 1;
    int n=2*m+1;
    for(int j=0;j<n;j++) {
        const double *s=seeds+14*j;
        cdd r=readz(s+2),a=readz(s+6),b=readz(s+10);
        head[j]=s[0];
        tail[j]=s[1];
        for(int k=0;k<m;k++) {
            int l=(2*k+1)*n+j;
            head[l]=a.r.h;
            tail[l]=a.r.l;
            head[l+n]=b.i.h;
            tail[l+n]=b.i.l;
            a=mul(a,r);
            b=mul(b,r);
        }
    }
    return 0;
}

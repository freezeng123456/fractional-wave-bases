/* Uniform halfstep midpoint with one double-double coefficient pass per mode.
   See FASTTIME.md. Keep the original arithmetic and TwoSum from C82 intact. */
#include "../../cycle82/temporal/temporal82.c"

typedef struct { double a,b,p,q,iw; } rotation;

static inline rotation coefficients(dd om) {
    dd H=reald(0x1p-6), t=mul(H,om), z=inv(add(reald(1.),mul(t,t)));
    dd a=add(twice(z),reald(-1.)), b=twice(mul(t,z));
    dd p=mul(H,b), q=twice(mul(H,z));
    return (rotation){a.h,b.h,p.h,q.h,inv(om).h};
}

static inline void sweep(int n, rotation s, const double *c,
                         double *restrict u, double *restrict v) {
    double x=0.,y=0.;
    for(int i=0;i<n;i++) {
        double f=c[i];
        double X=fma(s.a,x,fma(s.b,y,s.p*f));
        double Y=fma(s.a,y,fma(-s.b,x,s.q*f));
        x=X; y=Y;
        u[i]=s.iw*X; v[i]=Y;
    }
}

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(SCALAR84)
#include <arm_neon.h>
#define WIDTH84 2
typedef float64x2_t vec;
/* Lanes represent adjacent modes. Transpose successive time pairs on store. */
static inline void sweep2(int n, rotation s, rotation t, const double *c,
                          double *restrict u, double *restrict v) {
    const vec a={s.a,t.a}, b={s.b,t.b}, p={s.p,t.p}, q={s.q,t.q}, iw={s.iw,t.iw};
    vec x={0.,0.},y={0.,0.};
    int i=0;
    for(;i+1<n;i+=2) {
        vec f=vdupq_n_f64(c[i]),g=vdupq_n_f64(c[i+1]);
        vec X=vfmaq_f64(vfmaq_f64(p*f,b,y),a,x);
        vec Y=vfmaq_f64(vfmsq_f64(q*f,b,x),a,y);
        x=vfmaq_f64(vfmaq_f64(p*g,b,Y),a,X);
        y=vfmaq_f64(vfmsq_f64(q*g,b,X),a,Y);
        vec U=iw*X,V=iw*x;
        vst1q_f64(u+i,vzip1q_f64(U,V));
        vst1q_f64(u+n+i,vzip2q_f64(U,V));
        vst1q_f64(v+i,vzip1q_f64(Y,y));
        vst1q_f64(v+n+i,vzip2q_f64(Y,y));
    }
    if(i<n) {
        vec f=vdupq_n_f64(c[i]);
        vec U=iw*vfmaq_f64(vfmaq_f64(p*f,b,y),a,x);
        vec Y=vfmaq_f64(vfmsq_f64(q*f,b,x),a,y);
        u[i]=U[0]; u[n+i]=U[1];
        v[i]=Y[0]; v[n+i]=Y[1];
    }
}
#else
#define WIDTH84 1
#endif

int rotate84(int n,int k,int r,const double *h,const double *w,const double *c,
             double *restrict u,double *restrict v) {
    volatile double tiny=DBL_MIN;
    if (fegetround()!=FE_TONEAREST || tiny*.5*2.!=tiny) return 1;
    for(int i=0;i<n;i++) {
        if (h[i]!=0x1p-6) return 2;
        for(int j=0;j<r;j++) {
            double t=fabs(c[j*n+i]);
            if (!(t==0. || (t>=0x1p-392 && t<=1.))) return 3;
        }
    }
    for(int m=0;m<k;m+=WIDTH84) {
        int count=k-m>=WIDTH84 ? WIDTH84 : 1;
        rotation s[WIDTH84];
        for(int l=0;l<count;l++) {
            int i=2*(m+l);
            if (!(fabs(w[i])<=0x1p70 && fabs(w[i+1])<=0x1p70)) return 4;
            dd om=pair(w[i],w[i+1]);
            if (!(om.h>=1. && om.h<=0x1p15)) return 4;
            s[l]=coefficients(om);
        }
        for(int j=0;j<r;j++) {
            int idx=(j*k+m)*n;
#if WIDTH84 == 2
            if (count==2) sweep2(n,s[0],s[1],c+j*n,u+idx,v+idx);
            else
#endif
            sweep(n,s[0],c+j*n,u+idx,v+idx);
        }
    }
    return 0;
}

/* Variable halfstep midpoint. C82 coefficient arithmetic and C84 updates.
   Each distinct binary64 halfstep is tabulated once per mode per call. */
#include "../../cycle82/temporal/temporal82.c"
#include <stdint.h>
#include <string.h>

enum { NMAX87 = 768, NSLOT87 = 2048 };

typedef struct { double a,b,p,q; } rotation;

static inline rotation coefficients(double h,dd om) {
    dd H=reald(h), t=mul(H,om), z=inv(add(reald(1.),mul(t,t)));
    dd a=add(twice(z),reald(-1.)), b=twice(mul(t,z));
    dd p=mul(H,b), q=twice(mul(H,z));
    return (rotation){a.h,b.h,p.h,q.h};
}

static inline void sweep(int n,const uint16_t *ids,const rotation *table,
                         double iw,const double *c,double *restrict u,double *restrict v) {
    double x=0.,y=0.;
    for(int i=0;i<n;i++) {
        const rotation s=table[ids[i]];
        double f=c[i];
        double X=fma(s.a,x,fma(s.b,y,s.p*f));
        double Y=fma(s.a,y,fma(-s.b,x,s.q*f));
        x=X; y=Y;
        u[i]=iw*X; v[i]=Y;
    }
}

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(SCALAR87)
#include <arm_neon.h>
#define WIDTH87 2
typedef float64x2_t vec;
typedef struct { vec a,b,p,q; } rotation2;

/* SIMD lanes are adjacent modes, with the same schedule and load. */
static inline void sweep2(int n,const uint16_t *ids,const rotation2 *table,
                          vec iw,const double *c,double *restrict u,double *restrict v) {
    vec x={0.,0.},y={0.,0.};
    int i=0;
    for(;i+1<n;i+=2) {
        const rotation2 s=table[ids[i]], t=table[ids[i+1]];
        vec f=vdupq_n_f64(c[i]),g=vdupq_n_f64(c[i+1]);
        vec X=vfmaq_f64(vfmaq_f64(s.p*f,s.b,y),s.a,x);
        vec Y=vfmaq_f64(vfmsq_f64(s.q*f,s.b,x),s.a,y);
        x=vfmaq_f64(vfmaq_f64(t.p*g,t.b,Y),t.a,X);
        y=vfmaq_f64(vfmsq_f64(t.q*g,t.b,X),t.a,Y);
        vec U=iw*X,V=iw*x;
        vst1q_f64(u+i,vzip1q_f64(U,V));
        vst1q_f64(u+n+i,vzip2q_f64(U,V));
        vst1q_f64(v+i,vzip1q_f64(Y,y));
        vst1q_f64(v+n+i,vzip2q_f64(Y,y));
    }
    if(i<n) {
        const rotation2 s=table[ids[i]];
        vec f=vdupq_n_f64(c[i]);
        vec U=iw*vfmaq_f64(vfmaq_f64(s.p*f,s.b,y),s.a,x);
        vec Y=vfmaq_f64(vfmsq_f64(s.q*f,s.b,x),s.a,y);
        u[i]=U[0]; u[n+i]=U[1];
        v[i]=Y[0]; v[n+i]=Y[1];
    }
}
#else
#define WIDTH87 1
#endif

int rotate87(int n,int k,int r,const double *h,const double *w,const double *c,
             double *restrict u,double *restrict v,int *nunique) {
    volatile double tiny=DBL_MIN;
    if (fegetround()!=FE_TONEAREST || tiny*.5*2.!=tiny) return 1;
    if (n<1 || n>NMAX87 || k<1 || k>513 || (r!=2 && r!=4)) return 5;
    uint16_t slot[NSLOT87]={0},rep[NMAX87],ids[NMAX87];
    unsigned count=0;
    for(int i=0;i<n;i++) {
        if (!(h[i]>=0x1p-14 && h[i]<=0x1p-6)) return 2;
        for(int j=0;j<r;j++) {
            double t=fabs(c[j*n+i]);
            if (!(t==0. || (t>=0x1p-392 && t<=1.))) return 3;
        }
        /* Hash for lookup only. Collisions require exact binary64 equality. */
        uint64_t bits;
        memcpy(&bits,h+i,sizeof bits);
        unsigned p=(unsigned)((bits*UINT64_C(0x9e3779b97f4a7c15))>>53);
        while (slot[p] && h[rep[slot[p]-1]]!=h[i]) p=(p+1)&(NSLOT87-1);
        if (!slot[p]) {
            rep[count]=(uint16_t)i;
            slot[p]=(uint16_t)++count;
        }
        ids[i]=(uint16_t)(slot[p]-1);
    }
    *nunique=(int)count;
    union {
        rotation one[NMAX87];
#if WIDTH87 == 2
        rotation2 two[NMAX87];
#endif
    } table;
    for(int m=0;m<k;m+=WIDTH87) {
        int width=k-m>=WIDTH87 ? WIDTH87 : 1;
        dd om[WIDTH87];
        for(int l=0;l<width;l++) {
            int i=2*(m+l);
            if (!(fabs(w[i])<=0x1p70 && fabs(w[i+1])<=0x1p70)) return 4;
            om[l]=pair(w[i],w[i+1]);
            if (!(om[l].h>=1. && om[l].h<=0x1p15)) return 4;
        }
#if WIDTH87 == 2
        if (width==2) {
            vec iw={inv(om[0]).h,inv(om[1]).h};
            for(unsigned d=0;d<count;d++) {
                rotation s=coefficients(h[rep[d]],om[0]),t=coefficients(h[rep[d]],om[1]);
                table.two[d]=(rotation2){{s.a,t.a},{s.b,t.b},{s.p,t.p},{s.q,t.q}};
            }
            for(int j=0;j<r;j++) {
                int idx=(j*k+m)*n;
                sweep2(n,ids,table.two,iw,c+j*n,u+idx,v+idx);
            }
            continue;
        }
#endif
        double iw=inv(om[0]).h;
        for(unsigned d=0;d<count;d++) table.one[d]=coefficients(h[rep[d]],om[0]);
        for(int j=0;j<r;j++) {
            int idx=(j*k+m)*n;
            sweep(n,ids,table.one,iw,c+j*n,u+idx,v+idx);
        }
    }
    return 0;
}

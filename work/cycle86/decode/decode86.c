/* Prefix contract and error bound in DECODE.md. Each row starts from rest.
   Compile without contraction or reassociation. */
#include <float.h>
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(SCALAR86)
#include <arm_neon.h>
#define NEON86 1
#else
#define NEON86 0
#endif

static inline int valid(const double *p, int count) {
    const uint64_t cap = UINT64_C(1223)<<52, mask = UINT64_MAX>>1;
    int j = 0;
#if NEON86
    uint64x2_t bad = vdupq_n_u64(0);
    for (; j+1<count; j+=2) {
        uint64x2_t bits = vreinterpretq_u64_f64(vabsq_f64(vld1q_f64(p+j)));
        bad = vorrq_u64(bad,vcgtq_u64(bits,vdupq_n_u64(cap)));
    }
    if (bad[0] | bad[1]) return 0;
#endif
    for (; j<count; j++) {
        uint64_t bits;
        memcpy(&bits,p+j,sizeof bits);
        if ((bits & mask) > cap) return 0;
    }
    return 1;
}

static inline void one(int N, double r, double negb, double w, const double *p,
                       double *restrict u, double *restrict v) {
    double q=0;
    for (int j=0; j<N; j++) {
        double x=p[j], t=fma(r,x,q);
        q=fma(r,q,negb*x);
        u[j]=w*(x-t);
        v[j]=.5*(x+t);
    }
}

#if NEON86
typedef float64x2_t vec;
static inline void two(int N, double r, double negb, double w, const double *p,
                       double *restrict u, double *restrict v) {
    vec q={0.,0.};
    int j=0;
    for (; j+1<N; j+=2) {
        vec a=vld1q_f64(p+j), b=vld1q_f64(p+N+j);
        vec x=vzip1q_f64(a,b), y=vzip2q_f64(a,b);
        vec t=vfmaq_n_f64(q,x,r);
        q=vfmaq_n_f64(vmulq_n_f64(x,negb),q,r);
        vec s=vfmaq_n_f64(q,y,r);
        q=vfmaq_n_f64(vmulq_n_f64(y,negb),q,r);
        vec U=vmulq_n_f64(x-t,w), u1=vmulq_n_f64(y-s,w);
        vec V=vmulq_n_f64(x+t,.5), v1=vmulq_n_f64(y+s,.5);
        vst1q_f64(u+j,vzip1q_f64(U,u1));
        vst1q_f64(u+N+j,vzip2q_f64(U,u1));
        vst1q_f64(v+j,vzip1q_f64(V,v1));
        vst1q_f64(v+N+j,vzip2q_f64(V,v1));
    }
    if (j<N) {
        vec x={p[j],p[N+j]}, t=vfmaq_n_f64(q,x,r);
        vec U=vmulq_n_f64(x-t,w), V=vmulq_n_f64(x+t,.5);
        u[j]=U[0]; u[N+j]=U[1]; v[j]=V[0]; v[N+j]=V[1];
    }
}
#endif

int decode86(int n,int N,double r,double negb,double w,const double *p,
             double *restrict u,double *restrict v) {
    volatile double tiny=DBL_MIN;
    if (fegetround()!=FE_TONEAREST || tiny*.5*2.!=tiny) return 1;
    if (!valid(p,n*N)) return 2;
    int i=0;
#if NEON86
    for (; i+1<n; i+=2) two(N,r,negb,w,p+i*N,u+i*N,v+i*N);
#endif
    for (; i<n; i++) one(N,r,negb,w,p+i*N,u+i*N,v+i*N);
    return 0;
}

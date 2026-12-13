/* Optional 16-step independent blocks and logarithmic affine scan. */
#include "decode86.c"
#define BL 16
#define LMAX 96

static inline double chunk86(const double *p,const double *a) {
#if NEON86
    vec q0={0.,0.},q1=q0,q2=q0,q3=q0;
    for (int k=0;k<BL;k+=8) {
        q0=vfmaq_f64(q0,vld1q_f64(p+k),vld1q_f64(a+k));
        q1=vfmaq_f64(q1,vld1q_f64(p+k+2),vld1q_f64(a+k+2));
        q2=vfmaq_f64(q2,vld1q_f64(p+k+4),vld1q_f64(a+k+4));
        q3=vfmaq_f64(q3,vld1q_f64(p+k+6),vld1q_f64(a+k+6));
    }
    return vaddvq_f64((q0+q1)+(q2+q3));
#else
    double q=0.;
    for (int k=0;k<BL;k++) q=fma(p[k],a[k],q);
    return q;
#endif
}

static inline void block1(int N,double r,double negb,double w,const double *p,
                          double *restrict u,double *restrict v,double q) {
    for (int j=0;j<N;j++) {
        double x=p[j], t=fma(r,x,q);
        q=fma(r,q,negb*x);
        u[j]=w*(x-t);
        v[j]=.5*(x+t);
    }
}

#if NEON86
static inline void block2(double r,double negb,double w,const double *p,
                          double *restrict u,double *restrict v, vec q) {
    for (int j=0;j<BL;j+=2) {
        vec a=vld1q_f64(p+j), b=vld1q_f64(p+BL+j);
        vec x=vzip1q_f64(a,b), y=vzip2q_f64(a,b);
        vec t=vfmaq_n_f64(q,x,r);
        q=vfmaq_n_f64(vmulq_n_f64(x,negb),q,r);
        vec s=vfmaq_n_f64(q,y,r);
        q=vfmaq_n_f64(vmulq_n_f64(y,negb),q,r);
        vec U=vmulq_n_f64(x-t,w), u1=vmulq_n_f64(y-s,w);
        vec V=vmulq_n_f64(x+t,.5), v1=vmulq_n_f64(y+s,.5);
        vst1q_f64(u+j,vzip1q_f64(U,u1));
        vst1q_f64(u+BL+j,vzip2q_f64(U,u1));
        vst1q_f64(v+j,vzip1q_f64(V,v1));
        vst1q_f64(v+BL+j,vzip2q_f64(V,v1));
    }
}
#endif

static inline void row86(int N,double r,double negb,double w,const double *a,
                         const double *p,double *restrict u,double *restrict v) {
    double src[LMAX];
    int K=(N-1)/BL;
    src[0]=0.;
    for (int i=1;i<=K;i++) src[i]=chunk86(p+(i-1)*BL,a);
    /* Inclusive Brent-Kung scan. Within each level all writes are disjoint
       and no entry on the left of an update is written by another update. */
    int level=0;
    for (int d=1;2*d<=K;d*=2,level++)
        for (int i=2*d;i<=K;i+=2*d)
            src[i]=fma(a[BL+level],src[i-d],src[i]);
    while (level>0) {
        int d=1<<(--level);
        for (int i=3*d;i<=K;i+=2*d)
            src[i]=fma(a[BL+level],src[i-d],src[i]);
    }
    int i=0;
#if NEON86
    for (;(i+2)*BL<=N;i+=2)
        block2(r,negb,w,p+i*BL,u+i*BL,v+i*BL,vld1q_f64(src+i));
#endif
    for (;i<=K;i++) {
        int n=N-i*BL;
        block1(n>BL?BL:n,r,negb,w,p+i*BL,u+i*BL,v+i*BL,src[i]);
    }
}

int blocks86(int n,int N,double r,double negb,double w,const double *a,
             const double *p,double *restrict u,double *restrict v) {
    volatile double tiny=DBL_MIN;
    if (fegetround()!=FE_TONEAREST || tiny*.5*2.!=tiny) return 1;
    if (!valid(p,n*N)) return 2;
    for (int i=0;i<n;i++) row86(N,r,negb,w,a,p+i*N,u+i*N,v+i*N);
    return 0;
}

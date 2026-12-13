/* Variable-step block scan. Reuse C87's arithmetic screens and NEON definitions. */
#include "../../cycle87/codec/codec87.c"

/* w[a:b] are the weights of the zero-start terminal dot product.
   w[b-1] = d_(b-1), w[j] = d_j product_{k>j} c_k. */
int terminal89(int n, int N, int a, int b, const double *d, const double *y,
               double *alpha, double *beta) {
    if (!ieee()) return 1;
    const int m=b-a;
    if (b==N) { /* Last block needs no outgoing state. */
        for (int i=0;i<n;i++) if (!valid(y+i*N+a,m)) return 2;
        return 0;
    }
    double w[768],p=1.;
    for (int j=b-1;j>=a;j--) {
        w[j-a]=p*d[6*j+4];
        p*=d[6*j+5];
    }
    *alpha=p;
    const double *base=y+a;
#if NEON87
    const uint64x2_t cap=vdupq_n_u64(UINT64_C(1223)<<52);
    uint64x2_t bad=vdupq_n_u64(0);
#endif
    for (int i=0;i<n;i++) {
        y=base+i*N;
        int j=0;
        double t=0.;
#if NEON87
        vec u0={0.,0.},u1={0.,0.},u2={0.,0.},u3={0.,0.};
        for (;j+7<m;j+=8) {
            vec x0=vld1q_f64(y+j),x1=vld1q_f64(y+j+2);
            vec x2=vld1q_f64(y+j+4),x3=vld1q_f64(y+j+6);
            uint64x2_t b0=vcgtq_u64(vreinterpretq_u64_f64(vabsq_f64(x0)),cap);
            uint64x2_t b1=vcgtq_u64(vreinterpretq_u64_f64(vabsq_f64(x1)),cap);
            uint64x2_t b2=vcgtq_u64(vreinterpretq_u64_f64(vabsq_f64(x2)),cap);
            uint64x2_t b3=vcgtq_u64(vreinterpretq_u64_f64(vabsq_f64(x3)),cap);
            bad=vorrq_u64(bad,vorrq_u64(vorrq_u64(b0,b1),vorrq_u64(b2,b3)));
            u0=vfmaq_f64(u0,x0,vld1q_f64(w+j));
            u1=vfmaq_f64(u1,x1,vld1q_f64(w+j+2));
            u2=vfmaq_f64(u2,x2,vld1q_f64(w+j+4));
            u3=vfmaq_f64(u3,x3,vld1q_f64(w+j+6));
        }
        t=vaddvq_f64(vaddq_f64(vaddq_f64(u0,u1),vaddq_f64(u2,u3)));
#endif
        if (!valid(y+j,m-j)) return 2;
        for (;j<m;j++) t=fma(y[j],w[j],t);
        beta[i]=t;
    }
#if NEON87
    if (bad[0]|bad[1]) return 2;
#endif
    return 0;
}

/* beta has shape (B,n). Row 0 is initially zero and row (r+1) holds
   the beta of block r. It is replaced by the incoming state for r+1. */
int fold89(int n,int B,const double *alpha,double *beta) {
    if (!ieee()) return 1;
    for (int r=0;r+1<B;r++,beta+=n) {
        int i=0;
#if NEON87
        for (;i+1<n;i+=2)
            vst1q_f64(beta+n+i,vfmaq_n_f64(vld1q_f64(beta+n+i),vld1q_f64(beta+i),alpha[r]));
#endif
        for (;i<n;i++) beta[i+n]=fma(alpha[r],beta[i],beta[i+n]);
    }
    return 0;
}

#if NEON87
static inline void pair89(const double *d,vec x,vec *q,vec *u,vec *v) {
    *u=vfmaq_n_f64(vmulq_n_f64(x,d[2]),*q,d[3]);
    *v=vfmaq_n_f64(vmulq_n_f64(x,d[0]),*q,d[1]);
    *q=vfmaq_n_f64(vmulq_n_f64(x,d[4]),*q,d[5]);
}
static inline void store89(double *p,int N,vec a,vec b) {
    vst1q_f64(p,vtrn1q_f64(a,b));
    vst1q_f64(p+N,vtrn2q_f64(a,b));
}
static inline void four89(int N,int m,const double *d,const double *y,
                          const double *q0,double *u,double *v) {
    vec q=vld1q_f64(q0),r=vld1q_f64(q0+2);
    int j=0;
    for (;j+1<m;j+=2,d+=12) {
        vec A=vld1q_f64(y+j),B=vld1q_f64(y+N+j);
        vec C=vld1q_f64(y+2*N+j),D=vld1q_f64(y+3*N+j);
        vec Ua,Va,Ub,Vb,Uc,Vc,Ud,Vd;
        pair89(d,vtrn1q_f64(A,B),&q,&Ua,&Va);
        pair89(d,vtrn1q_f64(C,D),&r,&Uc,&Vc);
        pair89(d+6,vtrn2q_f64(A,B),&q,&Ub,&Vb);
        pair89(d+6,vtrn2q_f64(C,D),&r,&Ud,&Vd);
        store89(u+j,N,Ua,Ub); store89(v+j,N,Va,Vb);
        store89(u+2*N+j,N,Uc,Ud); store89(v+2*N+j,N,Vc,Vd);
    }
    if (j<m) {
        vec A={y[j],y[N+j]}, B={y[2*N+j],y[3*N+j]}, Ua,Va,Ub,Vb;
        pair89(d,A,&q,&Ua,&Va); pair89(d,B,&r,&Ub,&Vb);
        u[j]=Ua[0]; u[j+N]=Ua[1]; u[j+2*N]=Ub[0]; u[j+3*N]=Ub[1];
        v[j]=Va[0]; v[j+N]=Va[1]; v[j+2*N]=Vb[0]; v[j+3*N]=Vb[1];
    }
}
#endif
int output89(int n,int N,int a,int b,const double *d,const double *y,
             const double *q0,double *u,double *v) {
    if (!ieee()) return 1;
    int i=0;
    d+=6*a; y+=a; u+=a; v+=a;
#if NEON87
    for (;i+3<n;i+=4)
        four89(N,b-a,d,y+i*N,q0+i,u+i*N,v+i*N);
#endif
    for (;i<n;i++) {
        double q=q0[i];
        for (int j=0;j<b-a;j++) {
            int l=i*N+j;
            double x=y[l];
            v[l]=fma(d[6*j+1],q,d[6*j]*x);
            u[l]=fma(d[6*j+3],q,d[6*j+2]*x);
            q=fma(d[6*j+5],q,d[6*j+4]*x);
        }
    }
    return 0;
}

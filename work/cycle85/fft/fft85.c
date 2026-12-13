/* C85. Real causal two-source convolution. See FFT.md for arithmetic model.
   Half-zero radix-four DIF, persistent scrambled frequencies, inverse DIT.
   Each complex time series packs two neighboring sites of the same field. */
#include <float.h>
#include <fenv.h>
#include <stdint.h>
#include <math.h>
#include <stddef.h>
#include <string.h>
#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "IEEE binary64 required"
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
typedef float64x2_t V;
static inline V load(const double *x) {return vld1q_f64(x);}
static inline void save(double *x,V v) {vst1q_f64(x,v);}
static inline V ma(V a,V b,V c) {return vfmaq_f64(c,a,b);}
static inline V zip0(V a,V b) {return vzip1q_f64(a,b);}
static inline V zip1(V a,V b) {return vzip2q_f64(a,b);}
#else
typedef double V __attribute__((vector_size(16)));
static inline V load(const double *x) {return (V){x[0],x[1]};}
static inline void save(double *x,V v) {x[0]=v[0]; x[1]=v[1];}
static inline V ma(V a,V b,V c) {return (V){fma(a[0],b[0],c[0]),fma(a[1],b[1],c[1])};}
static inline V zip0(V a,V b) {return (V){a[0],b[0]};}
static inline V zip1(V a,V b) {return (V){a[1],b[1]};}
#endif
typedef struct { V r,i; } Z;
typedef struct { Z b,c,d; } T;
static inline Z plus(Z a,Z b) {return (Z){a.r+b.r,a.i+b.i};}
static inline Z minus(Z a,Z b) {return (Z){a.r-b.r,a.i-b.i};}
static inline Z timesi(Z z) {return (Z){-z.i,z.r};}
static inline Z times(Z a,Z b) {
    return (Z){ma(a.r,b.r,-(a.i*b.i)),ma(a.r,b.i,a.i*b.r)};
}
static inline Z times_star(Z a,Z b) {
    return (Z){ma(a.r,b.r,a.i*b.i),ma(-a.r,b.i,a.i*b.r)};
}
static inline Z get(const double *r,const double *i,int j) {
    return (Z){load(r+j),i?load(i+j):(V){0.,0.}};
}
static inline void put(double *r,double *i,int j,Z z,double scale) {
    save(r+j,z.r*scale);
    if(i) save(i+j,z.i*scale);
}
static inline Z even(Z a,Z b) {return (Z){zip0(a.r,b.r),zip0(a.i,b.i)};}
static inline Z odd(Z a,Z b) {return (Z){zip1(a.r,b.r),zip1(a.i,b.i)};}

/* Physical group length is twice 'width', each Z holds two complex values.
   The final groups of length 2 or 4 are transposed across adjacent groups. */
static inline void forward(int N,const T *restrict w,const double *r,
                           const double *i,Z *restrict z) {
    int m=N/4;
    for(int j=0;j<m;j++) {
        const Z a=get(r,i,2*j), b=get(r,i,2*(j+m));
        z[j]=plus(a,b);
        z[j+m]=times(minus(a,timesi(b)),w[j].b);
        z[j+2*m]=times(minus(a,b),w[j].c);
        z[j+3*m]=times(plus(a,timesi(b)),w[j].d);
    }
    w+=m;
    int width=m;
    for(;width>2;width/=4) {
        m=width/4;
        for(int k=0;k<N;k+=width) {
            Z *p=z+k;
            for(int j=0;j<m;j++) {
                const Z a=p[j], b=p[j+m], c=p[j+2*m], d=p[j+3*m];
                const Z ac=plus(a,c), bd=plus(b,d), ca=minus(a,c), db=timesi(minus(b,d));
                p[j]=plus(ac,bd);
                p[j+m]=times(minus(ca,db),w[j].b);
                p[j+2*m]=times(minus(ac,bd),w[j].c);
                p[j+3*m]=times(plus(ca,db),w[j].d);
            }
        }
        w+=m;
    }
    if(width==1) {
        for(int j=0;j<N;j+=2) {
            const Z a=even(z[j],z[j+1]), b=odd(z[j],z[j+1]);
            z[j]=plus(a,b); z[j+1]=minus(a,b);
        }
    } else {
        for(int j=0;j<N;j+=4) {
            const Z a=even(z[j],z[j+2]), b=odd(z[j],z[j+2]);
            const Z c=even(z[j+1],z[j+3]), d=odd(z[j+1],z[j+3]);
            const Z ac=plus(a,c), bd=plus(b,d), ca=minus(a,c), db=timesi(minus(b,d));
            z[j]=plus(ac,bd);
            z[j+1]=minus(ca,db);
            z[j+2]=minus(ac,bd);
            z[j+3]=plus(ca,db);
        }
    }
}
static inline Z dot(int j,int N,const Z *y,const Z *u) {
    return plus(times(y[j],u[j]),times(y[j+N],u[j+N]));
}

static inline void combine(int N,const T *restrict w,const Z *restrict y,const Z *restrict u,
                           Z *restrict z,double *r,double *i,int leading) {
    int width=N;
    while(width>2) {width/=4; w+=width;}
    if(width==1) {
        for(int j=0;j<N;j+=2) {
            const Z a=dot(j,N,y,u),b=dot(j+1,N,y,u);
            const Z c=plus(a,b), d=minus(a,b);
            z[j]=even(c,d); z[j+1]=odd(c,d);
        }
    } else {
        for(int j=0;j<N;j+=4) {
            const Z a=dot(j,N,y,u),b=dot(j+1,N,y,u),c=dot(j+2,N,y,u),d=dot(j+3,N,y,u);
            const Z ac=plus(a,c), bd=plus(b,d), ca=minus(a,c), db=timesi(minus(b,d));
            const Z a0=plus(ac,bd), a1=plus(ca,db), a2=minus(ac,bd), a3=minus(ca,db);
            z[j]=even(a0,a1); z[j+1]=even(a2,a3);
            z[j+2]=odd(a0,a1); z[j+3]=odd(a2,a3);
        }
    }
    for(int m=width;m<N/4;m*=4) {
        w-=m;
        for(int k=0;k<N;k+=4*m) {
            Z *p=z+k;
            for(int j=0;j<m;j++) {
                const Z a=p[j], b=times_star(p[j+m],w[j].b);
                const Z c=times_star(p[j+2*m],w[j].c), d=times_star(p[j+3*m],w[j].d);
                const Z ac=plus(a,c), bd=plus(b,d), ca=minus(a,c), db=timesi(minus(b,d));
                p[j]=plus(ac,bd);
                p[j+m]=plus(ca,db);
                p[j+2*m]=minus(ac,bd);
                p[j+3*m]=minus(ca,db);
            }
        }
    }
    const int m=N/4;
    w-=m;
    const double scale=0.5/N;
    for(int j=0;j<m;j++) {
        const Z a=z[j], b=times_star(z[j+m],w[j].b);
        const Z c=times_star(z[j+2*m],w[j].c), d=times_star(z[j+3*m],w[j].d);
        const Z ac=plus(a,c), bd=plus(b,d), ca=minus(a,c), db=timesi(minus(b,d));
        put(r,i,2*j,plus(ac,bd),scale);
        put(r,i,2*(j+m),plus(ca,db),scale);
    }
    if(leading) {
        memset(r,0,sizeof(double)*leading);
        if(i) memset(i,0,sizeof(double)*leading);
    }
}

static int valid(int n,int N) {
    volatile double tiny=DBL_MIN;
    return fegetround()==FE_TONEAREST && tiny*0.5*2.==tiny
         && n>=1 && n<=8192 && N>=128 && N<=4096 && !(N&(N-1));
}
int fft85_fit(int n,int N,const T *w,const double *y,Z *bank,double *sum) {
    if(!valid(n,N)) return -1;
    for(int j=0;j<4;j++) sum[j]=0.;
    for(int s=0;s<n;s+=2) for(int j=0;j<4;j++) {
        const double *r=y+(4*s+j)*N, *i=s+1<n?r+4*N:NULL;
        for(int l=0;l<1+(i!=NULL);l++) {
            const double *b=l?i:r;
            V acc={0.,0.};
#if defined(__aarch64__)
            uint64x2_t good=vdupq_n_u64(UINT64_MAX);
#endif
            for(int k=0;k<N;k+=2) {
                V t=load(b+k);
#if defined(__aarch64__)
                good=vandq_u64(good,vcleq_f64(vabsq_f64(t),vdupq_n_f64(0x1p200)));
#else
                if(!(fabs(t[0])<=0x1p200&&fabs(t[1])<=0x1p200)) return -2;
#endif
                acc=ma(t,t,acc);
            }
#if defined(__aarch64__)
            if(!(good[0]&&good[1])) return -2;
#endif
            sum[j]+=acc[0]+acc[1];
        }
        forward(N,w,r,i,bank);
        bank+=N;
    }
    for(int j=0;j<4;j++) sum[j]=sqrt(sum[j])*(1.+0x1p-36)+0x1p-470;
    return 0;
}
int fft85_apply(int n,int N,const T *w,const Z *bank,const double *x,Z *scratch,double *out) {
    if(!valid(n,N)) return -1;
    int leading=N;
    for(int j=0;j<N;j++) {
        if(!(fabs(x[j])<=0x1p200&&fabs(x[N+j])<=0x1p200)) return -2;
        if(leading==N&&(x[j]!=0.||x[j+N]!=0.)) leading=j;
    }
    if(leading==N) {memset(out,0,sizeof(double)*2*n*N); return 0;}
    forward(N,w,x,NULL,scratch);
    forward(N,w,x+N,NULL,scratch+N);
    for(int s=0;s<n;s+=2) for(int field=0;field<2;field++) {
        double *r=out+(2*s+field)*N, *i=s+1<n?r+2*N:NULL;
        combine(N,w,bank,scratch,scratch+2*N,r,i,leading);
        bank+=2*N;
    }
    return 0;
}

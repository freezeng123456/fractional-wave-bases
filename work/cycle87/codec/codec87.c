/* All arithmetic assumes FE_TONEAREST and gradual underflow.
   Build without contraction/reassociation. Proof and API in CODEC.md. */
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(SCALAR87)
#include <arm_neon.h>
#define NEON87 1
#else
#define NEON87 0
#endif

static inline int ieee(void){
    volatile double tiny=DBL_MIN;
    return fegetround()==FE_TONEAREST && tiny*.5*2.==tiny;
}

static inline int valid(const double *p, int count){
    const uint64_t cap=UINT64_C(1223)<<52, mask=UINT64_MAX>>1;
    int i=0;
#if NEON87
    uint64x2_t bad=vdupq_n_u64(0);
    for (;i+1<count;i+=2){
        uint64x2_t bits=vreinterpretq_u64_f64(vabsq_f64(vld1q_f64(p+i)));
        bad=vorrq_u64(bad,vcgtq_u64(bits,vdupq_n_u64(cap)));
    }
    if (bad[0]|bad[1]) return 0;
#endif
    for (;i<count;i++){
        uint64_t bits;
        memcpy(&bits,p+i,sizeof bits);
        if ((bits&mask)>cap) return 0;
    }
    return 1;
}

typedef struct {double h,l;} dd;
static inline dd val(double h){ return (dd){h,0.}; }

static inline dd quick(double a,double b){
    double s=a+b;
    return (dd){s,b-(s-a)};
}
static inline dd both(double a,double b){
    double s=a+b, v=s-a;
    return (dd){s,(a-(s-v))+(b-v)};
}
/* Nonnegative arguments only. Zeros are (0,0). */
static inline dd add(dd a,dd b){
    dd s=both(a.h,b.h);
    return quick(s.h,s.l+(a.l+b.l));
}
static inline dd mul(dd a,dd b){
    double x=a.h*b.h, e=fma(a.h,b.h,-x);
    return quick(x,fma(a.l,b.h,fma(a.h,b.l,e)));
}
static inline dd quo(dd a,dd b){
    double q=a.h/b.h, r=fma(-q,b.h,a.h);
    return quick(q,fma(-q,b.l,r+a.l)/b.h);
}
static inline dd root(dd a){
    if (a.h==0.) return val(0.);
    double q=sqrt(a.h), r=fma(-q,q,a.h);
    return quick(q,(r+a.l)/(2.*q));
}
/* Accurate absolute subtraction near one. */
static inline double muldiff(dd g,dd t){
    dd z=both(1.,-t.h);
    double d=(z.l-t.l);
    return fma(g.h,z.h,g.h*d+g.l*z.h);
}

/* h binary64 half-steps. r[j] = -1 or local reset column number. */
int factors87(int N,const double *h,double b,const int *r,
              double *enc,double *dec,double *Hs){
    if (!ieee()) return 1;
    dd one=val(1.), bb=mul(val(b),val(b)), p=val(0.), k=val(0.);
    for (int j=N-1;j>=0;j--){
        dd x=val(h[j]), t=val(2*h[j]), s=add(x,k);
        dd F=quo(t,s), f=quo(F,s), bx=mul(bb,x);
        dd A=mul(f,add(one,mul(bb,mul(k,k))));
        dd C=mul(f,add(one,mul(bx,x)));
        dd D=mul(mul(F,F),bb);
        dd R=add(C,p), T=quo(add(D,mul(A,p)),R);
        dd rr=root(R), tt=root(T), pp=root(p);
        dd L=quo(add(F,mul(k,p)),rr), H=quo(add(mul(F,bx),p),rr);
        dd vy=quo(one,mul(s,rr)), scale=quo(vy,tt);
        dd g=quo(mul(pp,f),mul(R,tt)), z=mul(bx,k);
        double *e=enc+4*j, *d=dec+6*j;
        e[0]=L.h; e[1]=H.h;
        e[2]=(r[j]<0)?0.:-mul(x,tt).h;
        e[3]=(r[j]<0)?0.:tt.h;
        d[0]=vy.h; d[1]=-mul(H,scale).h;
        d[2]=mul(x,vy).h; d[3]=mul(L,scale).h;
        d[4]=quo(pp,rr).h;
        d[5]=muldiff(g,z);
        k=x;
        p=(r[j]<0)?T:val(0.);
    }
    /* Majorize causal state Gramians by row sums on the N+1 boundaries. */
    double forward[2049], left=1., right=1., H=1.;
    forward[0]=1.;
    for (int j=0;j<N;j++){
        double c=dec[6*j+5];
        double rho=fmin(1.,fabs(c)+0x1p-49);
        forward[j+1]=left=1.+rho*left;
    }
    for (int j=N;j>=0;j--){
        H=fmax(H,forward[j]+right-1.);
        if (j>0){
            double c=dec[6*(j-1)+5];
            double rho=fmin(1.,fabs(c)+0x1p-49);
            right=1.+rho*right;
        }
    }
    *Hs=H*(1.+0x1p-37);
    return 0;
}

double amp87(int N,const double *h,const double *enc,double a){
    if (!ieee()) return -1.;
    double m=0.;
    for (int j=0;j<N;j++){
        const double *e=enc+4*j;
        double x=e[1]/a, y=e[3]/a;
        double w=(e[0]*e[0]+x*x+e[2]*e[2]+y*y)/(2*h[j]);
        m=fmax(m,w);
    }
    return sqrt(m)*(1.+0x1p-43);
}

#if NEON87
typedef float64x2_t vec;
#endif
int encode87(int n,int N,int nr,const int *idx,const double *enc,
             const double *u,const double *v,double *restrict y){
    if (!ieee()) return 1;
    if (!valid(u,n*N)||!valid(v,n*N)) return 2;
    int m=N+nr;
    for (int i=0;i<n;i++,u+=N,v+=N,y+=m){
        int j=0;
#if NEON87
        for (;j+1<N;j+=2){
            float64x2x4_t e=vld4q_f64(enc+4*j);
            vec a=vmulq_f64(e.val[0],vld1q_f64(v+j));
            vst1q_f64(y+j,vfmaq_f64(a,e.val[1],vld1q_f64(u+j)));
        }
#endif
        for (;j<N;j++) y[j]=fma(enc[4*j+1],u[j],enc[4*j]*v[j]);
        for (int l=0;l<nr;l++){
            j=idx[l];
            y[N+l]=fma(enc[4*j+3],u[j],enc[4*j+2]*v[j]);
        }
    }
    return 0;
}

static inline void one87(int N,int m,const int *r,const double *d,
                         const double *y,double *u,double *v){
    double q=0.;
    for (int j=0;j<N;j++,d+=6){
        double x=y[j];
        if (r[j]>=0) q=y[N+r[j]];
        v[j]=fma(d[1],q,d[0]*x);
        u[j]=fma(d[3],q,d[2]*x);
        q=fma(d[5],q,d[4]*x);
    }
}

#if NEON87
/* Advance four spatial histories at once. */
static inline void four87(int N,int m,const int *r,const double *d,
                          const double *y,double *u,double *v){
    vec q={0.,0.}, w={0.,0.};
    for (int j=0;j<N;j++,d+=6){
        vec x={y[j],y[j+m]}, z={y[j+2*m],y[j+3*m]};
        if (r[j]>=0){
            int l=N+r[j];
            q=(vec){y[l],y[l+m]};
            w=(vec){y[l+2*m],y[l+3*m]};
        }
        vec V=vfmaq_n_f64(vmulq_n_f64(x,d[0]),q,d[1]);
        vec W=vfmaq_n_f64(vmulq_n_f64(z,d[0]),w,d[1]);
        vec U=vfmaq_n_f64(vmulq_n_f64(x,d[2]),q,d[3]);
        vec Z=vfmaq_n_f64(vmulq_n_f64(z,d[2]),w,d[3]);
        q=vfmaq_n_f64(vmulq_n_f64(x,d[4]),q,d[5]);
        w=vfmaq_n_f64(vmulq_n_f64(z,d[4]),w,d[5]);
        v[j]=V[0]; v[j+N]=V[1]; v[j+2*N]=W[0]; v[j+3*N]=W[1];
        u[j]=U[0]; u[j+N]=U[1]; u[j+2*N]=Z[0]; u[j+3*N]=Z[1];
    }
}
#endif
int decode87(int n,int N,int nr,const int *r,const double *d,const double *y,
             double *restrict u,double *restrict v){
    int m=N+nr;
    if (!ieee()) return 1;
    if (!valid(y,n*m)) return 2;
    int i=0;
#if NEON87
    for (;i+3<n;i+=4) four87(N,m,r,d,y+i*m,u+i*N,v+i*N);
#endif
    for (;i<n;i++) one87(N,m,r,d,y+i*m,u+i*N,v+i*N);
    return 0;
}

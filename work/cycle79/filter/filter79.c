// Binary64 evaluation and a Q61 reusable phase table. See FILTER.md.
// No contraction or unsafe transformations. All integer ratios round to nearest.
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <fenv.h>
#include <float.h>
#pragma STDC FP_CONTRACT OFF
typedef int64_t I;
typedef __int128 L;
typedef struct { I x,y; } Pair;
typedef struct { double x,y; } Z;
#define Q (INT64_C(1)<<61)
_Static_assert(sizeof(Z)==16 && sizeof(Pair)==16 && DBL_MANT_DIG==53 &&
               DBL_MAX_EXP==1024 && FLT_EVAL_METHOD==0, "binary64 layout");
int f79_environment(void){
    volatile double s=DBL_MIN,t=s*0.5;
    return fegetround()==FE_TONEAREST && t!=0.0 && t+t==s;
}
// Require signed right shift to be arithmetic (checked in this translation unit).
_Static_assert((-3 >> 1) == -2, "arithmetic shift");
static inline I rn(L a){return (I)((a+(Q>>1))>>61);}
static inline I ratio(I a,I b){
    return (I)(((L)a*Q+(a<0 ? -(b>>1) : b>>1))/b);
}
static inline Pair mul(Pair a,Pair b){
    return (Pair){rn((L)a.x*b.x-(L)a.y*b.y),rn((L)a.x*b.y+(L)a.y*b.x)};
}
static inline Z asZ(Pair a){
    return (Z){(double)a.x*0x1p-61,(double)a.y*0x1p-61};
}
static inline Z times(Z a,Z b){
    return (Z){a.x*b.x-a.y*b.y,a.y*b.x+a.x*b.y};
}
static inline Z plus(Z a,Z b){return (Z){a.x+b.x,a.y+b.y};}
static inline Z minus(Z a,Z b){return (Z){a.x-b.x,a.y-b.y};}
static inline Z scale(Z a,double b){return (Z){a.x*b,a.y*b};}
static inline Z conjZ(Z a){return (Z){a.x,-a.y};}

// steps are halfsteps. R=M/2+1 complex columns per row.
void f79_setup(int N,int M,const Pair *roots,const I *beta,const double *steps,
               Z *restrict P,Z *restrict W,Z *restrict tw){
    const int R=M/2+1;
    for(int k=0;k<R;k++){
        tw[k]=conjZ(asZ(roots[k]));
        if(k && k<M/2)tw[M-k]=asZ(roots[k]);
    }
    Pair old[257];
    for(int k=0;k<R;k++)old[k]=(Pair){Q,0};
    for(int j=0;j<N;j++){
        const I b=beta[j],bb=rn((L)b*b);
        const double a=(double)(Q-b)*0x1p-61*(2.0*steps[j]);
        for(int k=0;k<R;k++){
            const I x=roots[k].x,y=roots[k].y,xb=x-b;
            const I d=rn((L)xb*xb+(L)y*y);
            const Pair G={ratio(rn((L)(Q+bb)*x)-2*b,d),
                          ratio(rn((L)(Q-bb)*y),d)};
            const Pair U={ratio(xb,d),ratio(-y,d)};
            const Pair prev={old[k].x,-old[k].y};
            W[j*R+k]=scale(asZ(mul(prev,U)),a);
            old[k]=mul(old[k],G);
            P[j*R+k]=asZ(old[k]);
        }
    }
}

// Odd core for arbitrary even M. Sum in a balanced tree, not a vendor BLAS.
static void transform(int M,int odd,const Z *restrict a,const Z *restrict tw,
                      const int *restrict perm,double *restrict out){
    Z buf[512],s[256];
    if(odd==1){
        for(int k=0;k<M;k++){
            const int j=perm[k];
            buf[k]=j<=M/2 ? a[j] : conjZ(a[M-j]);
        }
    }else{
        const int stride=M/odd;
        for(int g=0;g<M;g+=odd){
            for(int l=0;l<odd;l++){
                for(int k=0;k<odd;k++){
                    const int j=perm[g+k];
                    Z v=j<=M/2 ? a[j] : conjZ(a[M-j]);
                    s[k]=times(v,tw[(l*k%odd)*stride]);
                }
                for(int d=1;d<odd;d*=2)
                    for(int k=d;k<odd;k+=2*d)s[k-d]=plus(s[k-d],s[k]);
                buf[g+l]=s[0];
            }
        }
    }
    for(int d=odd;d<M/2;d*=2){
        const int stride=M/(2*d);
        for(int g=0;g<M;g+=2*d){
            for(int k=0;k<d;k++){
                const Z u=buf[g+k],v=times(buf[g+d+k],tw[k*stride]);
                buf[g+k]=plus(u,v);
                buf[g+d+k]=minus(u,v);
            }
        }
    }
    // Last stage. Projection to real coefficients is a contraction.
    for(int k=0;k<M/2;k++){
        const double u=buf[k].x,v=times(buf[M/2+k],tw[k]).x;
        out[k]=(u+v)/M;
        out[M/2+k]=(u-v)/M;
    }
}
static inline void rowadd(int R,Z *restrict a,const Z *restrict b){
    for(int k=0;k<R;k++)a[k]=plus(a[k],b[k]);
}

void f79_query(int N,int M,int odd,int serial,const double *restrict c,
               const Z *restrict P,const Z *restrict W,const Z *restrict tw,
               const int *restrict perm,Z *restrict tmp,double *restrict out){
    const int R=M/2+1;
    for(int j=0;j<N;j++){
        const double b=c[j];
        for(int k=0;k<R;k++)tmp[j*R+k]=scale(W[j*R+k],b);
    }
    if(serial){
        for(int j=1;j<N;j++)rowadd(R,tmp+j*R,tmp+(j-1)*R);
    }else{
        // Brent-Kung inclusive scan. All destinations are distinct in a level.
        int d=1;
        for(;2*d<=N;d*=2)
            for(int j=2*d-1;j<N;j+=2*d)rowadd(R,tmp+j*R,tmp+(j-d)*R);
        for(d/=2;d;d/=2)
            for(int j=3*d-1;j<N;j+=2*d)rowadd(R,tmp+j*R,tmp+(j-d)*R);
    }
    for(int j=0;j<N;j++){
        for(int k=0;k<R;k++)tmp[j*R+k]=times(P[j*R+k],tmp[j*R+k]);
        transform(M,odd,tmp+j*R,tw,perm,out+j*M);
    }
}

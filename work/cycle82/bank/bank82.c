// Checked rational cosine table for p in (1,8192].  No libm transcendental
// evaluation is relied on.  All checked arithmetic is fixed-point Q192.
#include <stdint.h>
#include <math.h>
typedef unsigned __int128 U;
typedef uint64_t W;
typedef struct { U l,h; } F;
typedef struct { F a,b; } Z;
#define ONE ((F){0,(U)1<<64})
#define ZERO ((F){0,0})
#define TINY(s) ((F){(U)1<<(192-(s)),0})

static inline int neg(F x){ return (int)(x.h>>127); }
static inline int gt(F x,F y){ return x.h>y.h || (x.h==y.h && x.l>y.l); } // unsigned
static inline F add(F a,F b){ U l=a.l+b.l;return (F){l,a.h+b.h+(l<a.l)}; }
static inline F sub(F a,F b){ return (F){a.l-b.l,a.h-b.h-(a.l<b.l)}; }
static inline F opp(F a){ return sub(ZERO,a); }
static inline F mag(F a){ return neg(a)?opp(a):a; }
static inline F integer(W v){ return (F){0,(U)v<<64}; }
static inline F half(F a){ return (F){(a.l>>1)|(a.h<<127),a.h>>1}; } // a >= 0
static inline F twice(F a){ return add(a,a); }
static inline F mul(F x,F y){
    int sign=neg(x)^neg(y);
    F a=mag(x),b=mag(y);
    W u[4]={(W)a.l,a.l>>64,(W)a.h,a.h>>64};
    W v[4]={(W)b.l,b.l>>64,(W)b.h,b.h>>64};
    W w[8]={0};
    for(int i=0;i<4;i++){
        W carry=0;
        for(int j=0;j<4;j++){
            U s=(U)u[i]*v[j]+w[i+j]+carry;
            w[i+j]=(W)s;
            carry=s>>64;
        }
        w[i+4]=carry;
    }
    F r={(U)w[3]+((U)w[4]<<64),(U)w[5]+((U)w[6]<<64)};
    return sign?opp(r):r;
}
static inline Z rotate(Z a,Z b){
    F x=mul(a.a,b.a),y=mul(a.b,b.b);
    return (Z){sub(x,y), sub(mul(add(a.a,a.b),add(b.a,b.b)),add(x,y))};
}
// Converts a finite double of magnitude below 2^62 to Q192 toward zero.
static inline F fixed(double x){
    if(x==0.)return ZERO;
    int e;
    W m=(W)(frexp(fabs(x),&e)*0x1p53);
    int n=e+139;
    F v;
    if(n>=128)v=(F){0,(U)m<<(n-128)};
    else if(n>=0)v=(F){(U)m<<n,n?((U)m>>(128-n)):0};
    else v=(F){n>-64?m>>(-n):0,0};
    return x<0?opp(v):v;
}
static inline double approx(F x){
    F a=mag(x);
    double d=(double)a.h*0x1p-64+(double)a.l*0x1p-192;
    return neg(x)?-d:d;
}
// 1/2 <= d < 2^47.  The iteration proposes. Only the residual is trusted.
static int inv(F d,F *out){
    double u0=1./approx(d);
    if(!(u0>0. && u0<3.))return 1;
    F u=fixed(u0);
    for(int i=0;i<2;i++){
        F r=sub(ONE,mul(d,u));
        if(gt(mag(r),half(ONE)))return 1;
        u=add(u,mul(u,r));
        if(gt(u,integer(3)))return 1;
    }
    *out=u;
    return gt(mag(sub(ONE,mul(d,u))),TINY(139));
}
static int unit(F p,F t,Z *z){
    F x=mul(p,t),q;
    if(inv(add(ONE,mul(x,x)),&q))return 1;
    z->a=sub(twice(q),ONE);
    z->b=twice(mul(x,q));
    return 0;
}
static int emit(F x,double *a,double *b){
    *a=approx(x);
    if(!(fabs(*a)<0x1p17))return 1;
    F y=sub(x,fixed(*a));
    *b=approx(y);
    if(!(fabs(*b)<0x1p-32))return 1;
    return gt(mag(sub(y,fixed(*b))),TINY(97));
}

// One untrusted cheap double-double step, to save full Q192 iterations.
typedef struct { double a,b; } D;
static inline D plus(D a,D b){
    double h=a.a+b.a,z=h-a.a;
    double l=((a.a-(h-z))+(b.a-z))+(a.b+b.b);
    return (D){h+l,(h-(h+l))+l};
}
static inline D minus(D a,D b){return plus(a,(D){-b.a,-b.b});}
static inline D times(D a,D b){
    double h=a.a*b.a,l=fma(a.a,b.a,-h)+(a.b*b.a+b.b*a.a);
    return (D){h+l,(h-(h+l))+l};
}
static F initial(int k,const double *p,double t){
    D one={1,0},two={2,0},r=one,i={0,0},a,b;
    double s=0.;
    for(int j=0;j<k;j++){
        if(j==0||j==k-1||p[j]!=p[j-1]){
            double v=j==k-1?1.:p[j];
            D x={v*t,fma(v,t,-(v*t))};
            D d=plus(one,times(x,x));
            double h=1./d.a;
            D q={h,h*(fma(-h,d.a,1.)-d.b*h)};
            a=minus(times(two,q),one);
            b=times(times(two,q),x);
        }
        s+=b.a;
        D w=minus(times(r,a),times(i,b));
        i=plus(times(r,b),times(i,a));
        r=w;
    }
    if(s<.1)return fixed(t);
    double delta=t*(i.a<0.?-r.a:r.a)/s;
    return fabs(delta)<.5*t?add(fixed(t),fixed(delta)):fixed(t);
}

int bank82(int k,const double *p,const double *seed,W *roots,double *hi,double *lo){
    if(k<2 || k>513)return 1;
    // row i uses weight times (b[i] C_(i-1) + d[i] C_i + b[i+1] C_(i+1))
    F scale[513],d[513]={ONE},b[514]={ZERO},c[513];
    scale[k-1]=ONE;
    for(int i=1;i<k;i++){
        if(!(p[i-1]>1. && p[i-1]<=8192.))return 1;
        F v=scale[i-1]=fixed(p[i-1]),q;
        if(inv(v,&q))return 2;
        F f=half(add(v,q));
        d[i]=add(f,ONE);
        d[i-1]=add(d[i-1],sub(f,ONE));
        b[i]=half(sub(v,q));
    }
    for(int j=0;j<k;j++){
        if(!(seed[j]>0. && seed[j]<1024.))return 3;
        F t=initial(k,p,seed[j]),weight=ZERO;
        for(int r=0;r<4;r++){
            if(!gt(t,ZERO) || gt(t,integer(1024)))return 3;
            Z z={ONE,ZERO},a;
            F s=ZERO;
            c[0]=ONE;
            for(int i=0;i<k;i++){
                if(i==0 || i==k-1 || p[i]!=p[i-1]){
                    if(unit(scale[i],t,&a))return 4;
                }
                s=add(s,a.b);
                z=rotate(z,a);
                if(i<k-1)c[i+1]=z.a;
            }
            F g;
            if(gt(half(ONE),s)||gt(s,integer(514))||inv(s,&g))return 5;
            if(!gt(mag(z.a),TINY(124))){
                weight=mul(a.b,g);
                break;
            }
            if(r==3)return 6;
            F h=mul(t,mul(z.a,g));
            t=neg(z.b)?sub(t,h):add(t,h);
        }
        roots[4*j]=(W)t.l;
        roots[4*j+1]=t.l>>64;
        roots[4*j+2]=(W)t.h;
        roots[4*j+3]=t.h>>64;
        for(int i=0;i<k;i++){
            F x=mul(d[i],c[i]);
            if(i>0)x=add(x,mul(b[i],c[i-1]));
            if(i+1<k)x=add(x,mul(b[i+1],c[i+1]));
            if(emit(mul(weight,x),hi+j*k+i,lo+j*k+i))return 7;
        }
    }
    return 0;
}

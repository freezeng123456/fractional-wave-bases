/* Checked real cosine table for grouped rational Chebyshev interpolation.
   See BASIS.md.  The factorization and both substitutions are untrusted. */
#include <stdint.h>
#include <float.h>
#include <fenv.h>
#include <math.h>
#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "requires binary64"
#endif

typedef struct { double h,l; } pair;
static inline void scalar(pair *x,double y) {
    double s=x->h+y, a=s-x->h;
    x->l+=(x->h-(s-a))+(y-a);
    x->h=s;
}
static inline void prod(pair *x,double y,double z) {
    double t=y*z;
    scalar(x,t);
    x->l+=fma(y,z,-t);
}
static inline void triple(pair *x,double y,double z,double w) {
    double t=y*z;
    prod(x,t,w);
    x->l+=fma(y,z,-t)*w;
}
static inline pair normpair(pair p) {
    double s=p.h+p.l, a=s-p.h;
    return (pair){s,(p.h-(s-a))+(p.l-a)};
}
static inline pair divpair(pair y,double h) {
    double d=y.h/h;
    return (pair){d,(fma(-d,h,y.h)+y.l)/h};
}
static inline double upper(double x) {return (1.+0x1p-26)*(x+0x1p-400);}

/* Before correction, y==NULL. On return r holds f-S(x+y).
   If emit==1, update double-double C,U and output upper bounds
   on [injected norm, state C defect, state U defect, C cast defect].
   C's incoming low part, U and its low part are updated in-place. */
int check82(int n,const int32_t *ptr,const int32_t *idx,const double *val,
        double a,double b,double p,const double *c,double *cl,double *u,double *ul,
        const double *x,const double *y,double *r,double *out,double *stats,int emit) {
    volatile double tiny=DBL_MIN;
    if (fegetround()!=FE_TONEAREST || tiny*0.5*2.!=tiny) return 1;
    double tau=b-a, xn=0., cn=0., un=0., rn=0., ln=0.;
    for(int i=0;i<n;++i) {
        double X=x[i], Y=y?y[i]:0., C=c[i], L=cl[i], U=u[i], T=ul[i];
        double Xabs=fabs(X)+fabs(Y), Cabs=fabs(C)+fabs(L), Uabs=fabs(U)+fabs(T);
        if(!(Xabs<=0x1p150 && Cabs<=0x1p150 && Uabs<=0x1p150))return 2;
        xn=fmax(xn,Xabs); cn=fmax(cn,Cabs); un=fmax(un,Uabs);
        pair z={0.,0.};
        for(int k=ptr[i];k<ptr[i+1];++k) {
            prod(&z,val[k],x[idx[k]]);
            if(y)prod(&z,val[k],y[idx[k]]);
        }
        prod(&z,-a,X);
        if(y)prod(&z,-a,Y);
        pair d=divpair(z,tau);
        pair w={U,0.};
        scalar(&w,T); prod(&w,p,C); prod(&w,p,L);
        scalar(&w,-X); scalar(&w,-Y);
        scalar(&w,d.h); scalar(&w,d.l);
        triple(&w,-p,p,d.h); triple(&w,-p,p,d.l);
        r[i]=w.h+w.l;
        rn=fma(r[i],r[i],rn);
        if(emit) {
            pair cp={C,0.}; scalar(&cp,L);
            prod(&cp,-2.*p,d.h); prod(&cp,-2.*p,d.l);
            cp=normpair(cp);
            pair up={-U,0.}; scalar(&up,-T);
            scalar(&up,2.*X); scalar(&up,2.*Y);
            scalar(&up,-2.*d.h); scalar(&up,-2.*d.l);
            up=normpair(up);
            out[i]=cp.h; cl[i]=cp.l;
            u[i]=up.h; ul[i]=up.l;
            ln=fma(cp.l,cp.l,ln);
        }
    }
    double unit=0x1p-90*sqrt((double)n); /* 2^16 u^2 sqrt(n) */
    stats[0]=upper((2./p)*(sqrt(rn)+unit*(p*p*xn+p*cn+un)));
    stats[1]=upper(unit*(p*xn+cn));
    stats[2]=upper(unit*(xn+un));
    stats[3]=upper(sqrt(ln));
    if(!isfinite(stats[0]+stats[1]+stats[2]+stats[3]))return 3;
    return 0;
}

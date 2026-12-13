/* Spatial pair check. See KERNEL.md. Compile with nearest-even binary64,
   no reassociation, no FTZ/DAZ, and only explicit FMA. Complex vectors
   use interleaved real, imaginary binary64 components. */
#include <stdint.h>
#include <float.h>
#include <fenv.h>
#include <math.h>
#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "requires binary64"
#endif
typedef struct {double h,l;} dd;
static inline void scalar(dd *x,double y) {
    double s=x->h+y, a=s-x->h;
    x->l+=(x->h-(s-a))+(y-a);
    x->h=s;
}
static inline void prod(dd *x,double y,double z) {
    double t=y*z;
    scalar(x,t);
    x->l+=fma(y,z,-t);
}
static inline void triple(dd *x,double y,double z,double w) {
    double t=y*z;
    prod(x,t,w);
    x->l+=fma(y,z,-t)*w;
}
static inline dd norm(dd x) {
    double s=x.h+x.l, a=s-x.h;
    return (dd){s,(x.h-(s-a))+(x.l-a)};
}
static inline dd divide(dd x,double d) {
    double h=x.h/d;
    return (dd){h,(fma(-h,d,x.h)+x.l)/d};
}
static inline double upper(double x) {return (1.+0x1p-26)*(x+0x1p-400);}

/* val is A-512I, in the identical sparsity pattern. On pass 1 zlo=NULL.
   On pass 2 zlo is an arbitrary correction, stored separately.
   Return local bounds on real and imaginary residuals, C and U update
   errors, and V and Z output errors excluding inherited and solve errors. */
int check84(int n, const int32_t *ptr, const int32_t *idx, const double *val,
            double u, double v, double *ch, double *cl, double *uh, double *ul,
            const double *zhi, const double *zlo, double *r, double *outV,
            double *outZ, double *stats) {
    volatile double tiny=DBL_MIN;
    if(fegetround()!=FE_TONEAREST || tiny*.5*2.!=tiny) return 1;
    double X=0., Y=0., C=0., U=0., R=0., I=0., V=0., Z=0.;
    for(int i=0;i<n;++i) {
        double xr=zhi[2*i], xi=zhi[2*i+1];
        double lr=zlo?zlo[2*i]:0., li=zlo?zlo[2*i+1]:0.;
        double c=ch[i], d=cl[i], a=uh[i], b=ul[i];
        double mx=fabs(xr)+fabs(lr), my=fabs(xi)+fabs(li);
        double mc=fabs(c)+fabs(d), ma=fabs(a)+fabs(b);
        if(!(mx<=0x1p150 && my<=0x1p150 && mc<=0x1p150 && ma<=0x1p150))return 2;
        X=fmax(X,mx); Y=fmax(Y,my); C=fmax(C,mc); U=fmax(U,ma);
        dd dr={0.,0.}, di={0.,0.};
        for(int j=ptr[i];j<ptr[i+1];++j) {
            int k=2*idx[j];
            prod(&dr,val[j],zhi[k]);
            prod(&di,val[j],zhi[k+1]);
            if(zlo) {
                prod(&dr,val[j],zlo[k]);
                prod(&di,val[j],zlo[k+1]);
            }
        }
        dr=divide(dr,1536.); di=divide(di,1536.);
        /* R+iI=U+pC-z+(1-p^2)Nz. */
        dd rr={a,0.}; scalar(&rr,b);
        prod(&rr,u,c); prod(&rr,u,d);
        scalar(&rr,-xr); scalar(&rr,-lr);
        scalar(&rr,dr.h); scalar(&rr,dr.l);
        triple(&rr,-u,u,dr.h); triple(&rr,-u,u,dr.l);
        triple(&rr, v,v,dr.h); triple(&rr, v,v,dr.l);
        triple(&rr,2.*u,v,di.h); triple(&rr,2.*u,v,di.l);
        dd ri={0.,0.};
        prod(&ri,v,c); prod(&ri,v,d);
        scalar(&ri,-xi); scalar(&ri,-li);
        scalar(&ri,di.h); scalar(&ri,di.l);
        triple(&ri,-u,u,di.h); triple(&ri,-u,u,di.l);
        triple(&ri, v,v,di.h); triple(&ri, v,v,di.l);
        triple(&ri,-2.*u,v,dr.h); triple(&ri,-2.*u,v,dr.l);
        r[2*i]=rr.h+rr.l; r[2*i+1]=ri.h+ri.l;
        R=fma(r[2*i],r[2*i],R); I=fma(r[2*i+1],r[2*i+1],I);
        if(zlo) {
            dd y=divide(norm((dd){xi,li}),v), ny=divide(norm(di),v);
            /* x=Re z+uy, y=Im z/v, C'=C-4u Nx, U'=U+4u Wy. */
            dd cp={c,0.}; scalar(&cp,d);
            prod(&cp,-4.*u,dr.h); prod(&cp,-4.*u,dr.l);
            triple(&cp,-4.*u,u,ny.h); triple(&cp,-4.*u,u,ny.l);
            cp=norm(cp);
            dd up={a,0.}; scalar(&up,b);
            prod(&up,4.*u,y.h); prod(&up,4.*u,y.l);
            prod(&up,-4.*u,ny.h); prod(&up,-4.*u,ny.l);
            up=norm(up);
            ch[i]=cp.h; cl[i]=cp.l; uh[i]=up.h; ul[i]=up.l;
            /* V=y-Nx-Ny, Z=Nx+Ny, intentionally unscaled. */
            dd z={dr.h,0.}; scalar(&z,dr.l);
            scalar(&z,ny.h); scalar(&z,ny.l);
            prod(&z,u,ny.h); prod(&z,u,ny.l);
            z=norm(z);
            dd w={y.h,0.}; scalar(&w,y.l);
            scalar(&w,-z.h); scalar(&w,-z.l);
            w=norm(w);
            outV[i]=w.h; outZ[i]=z.h;
            V=fma(w.l,w.l,V); Z=fma(z.l,z.l,Z);
        }
    }
    if(!zlo) return isfinite(R+I)?0:3;
    double unit=0x1p-92*sqrt((double)n); /* 16384 e^2 sqrt(n) */
    double h2=u*u+v*v, g=2.*u*v, D=Y/v;
    stats[0]=upper(sqrt(R)+unit*(U+u*C+(2.+h2)*X+g*Y));
    stats[1]=upper(sqrt(I)+unit*(v*C+(2.+h2)*Y+g*X));
    stats[2]=upper(unit*(C+4.*u*(X+u*D)));
    stats[3]=upper(unit*(U+8.*u*D));
    stats[4]=upper(sqrt(V)+unit*(X+(2.+u)*D));
    stats[5]=upper(sqrt(Z)+unit*(X+(1.+u)*D));
    for(int i=0;i<6;++i) if(!isfinite(stats[i]))return 3;
    return 0;
}

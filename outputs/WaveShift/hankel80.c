#include <stdint.h>
#include <float.h>
#include <math.h>
#include <fenv.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || FLT_EVAL_METHOD != 0
#error "requires binary64"
#endif
typedef struct {double a,b;} Z;
static inline Z mul(Z x,Z y){
    return (Z){fma(x.a,y.a,-x.b*y.b),fma(x.a,y.b,x.b*y.a)};
}
static void fft(int l, Z* restrict w,const Z* restrict tw){
    for(unsigned i=1,j=0;i<(unsigned)l;i++){
        unsigned h=l/2;
        for(;j&h;h>>=1)j^=h;
        j|=h;
        if(i<j){Z t=w[i];w[i]=w[j];w[j]=t;}
    }
    for(int h=1;h<l;h*=2){
        for(int i=0;i<l;i+=2*h)
            for(int j=0;j<h;j++){
                Z a=w[i+j],b=mul(w[i+j+h],tw[j*(l/(2*h))]);
                w[i+j]=(Z){(a.a+b.a)*.5,(a.b+b.b)*.5};
                w[i+j+h]=(Z){(a.a-b.a)*.5,(a.b-b.b)*.5};
            }
    }
}
static void apply(int l,int n,const double* restrict h,double ref,const Z* restrict tab,Z* restrict w){
    for(int i=0;i<n;i++){
        // positive for original halfsteps, negative for the conjugate factors
        double p=h[i];
        for(int j=0;j<=l/2;j++){
            double a=ref*tab[j].a,b=p*tab[j].b;
            double c=a*a,d=b*b,den=c+d;
            Z z={(c-d)/den,((2.*a)*b)/den};
            w[j]=mul(w[j],z);
        }
    }
}
int certificate80(int l,int n,const double* restrict h,double ref,const Z* restrict tab,
                  const Z* restrict tw,Z* restrict w){
    volatile double q=DBL_MIN;
    if (fegetround()!=FE_TONEAREST || q*.5==0. || q*.5*2!=q) return -1;
    for(int j=0;j<=l/2;j++)w[j]=(Z){1.,0.};
    apply(l,n,h,ref,tab,w);
    for(int j=1;j<l/2;j++)w[l-j]=(Z){w[j].a,-w[j].b};
    fft(l,w,tw);
    return 0;
}

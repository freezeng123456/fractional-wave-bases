/* Rigorous upper bound on the relative interpolation error of each wave field.
   See CONTOUR.md. Requires binary64, nearest, gradual underflow, strict evaluation. */
#include <math.h>
#include <stdint.h>
#define NX 640
#define NA 256
#define KMAX 512
#define NMAX 128
#define LOWPAD 0x1p-38
#define PAD 0x1p-26
static double max2(double a,double b){return a>b?a:b;}
static double min2(double a,double b){return a<b?a:b;}
/* x=log(rho) in either tail, or at one point. Return exp(-2 sum Green). */
static double green_product(double a,double b,double rho,int tail,const double* p,int k){
    const double n=a*a+rho*(rho+1.6*a),d=b*b+rho*(rho+1.6*b);
    const double r2=sqrt(n/d), r=sqrt(r2);
    const double cosine=sqrt(.5*(1.+(a*b+rho*(rho+.8*(a+b)))/sqrt(n*d)));
    const double R2=tail<0?a/b:1.,R=sqrt(R2);
    double G=1.;
    for(int i=0;i<k;i++){
        double v=1./p[i];
        double t=2*r*v/(r2+v*v);
        if(tail) t=min2(t,2*R*v/(R2+v*v));
        t=max2(0.,t*cosine-PAD);
        G*=((1.-t)/(1.+t));
    }
    return G+0x1p-960;
}
/* w=d*exp(i angle), sin(angle) bounded by A, d=2^(ij/8192). */
static double growth_product(const double* h,int n,double d,double A){
    double g=1.;
    for (int l=0;l<n;l++){
        double q=h[l]*d;
        double t=(2.*q*A)/(1.+q*q)+PAD;
        g*=(1.+t)/(1.-t);
    }
    return g;
}
double contour82(const double* h,int n,const double* p,int k,double a,double b,double* detail){
    if(!(n>=1 && n<=NMAX && k>=1 && k<=KMAX && a>=1. && a<b && b<=0x1p29))return INFINITY;
    double C1=0.,C2=0.;
    for(int l=0;l<n;l++){
        if(!(h[l]>=0x1p-14 && h[l]<=.125))return INFINITY;
        C1+=h[l]; C2+=1./h[l];
    }
    for(int l=0;l<k;l++)if(!(p[l]>1. && p[l]<=0x1p16 && p[l]*p[l]*a*(1.+LOWPAD)<b))return INFINITY;
    const double C=sqrt(C1*C2);
    /* factor[j] = 2^(j/8192) and s[j] >= sin((theta/2)*j/256). */
    double factor[NA+1],s[NA+1],d[NA+1];
    factor[0]=1.;
    for(int j=0;j<=NA;j++){
        if(j)factor[j]=factor[j-1]*0x1.00058ba01fba0p+0;
        d[j]=1.;
        double A=1.25*j/NA,B=A*A;
        s[j]=A*(1.-B*(1./6.-B*(1./120.-B*(1./5040.-B/362880.))))+LOWPAD;
    }
    double peak=0.,lo=0.,hi=0.,imax=0.,jmax=0.;
    for(int i=0;i<=NX;i++){
        double rho=d[NA]*d[NA];
        double G=green_product(a,b,rho,0,p,k);
        double local=0.,js=0.;
        for(int j=0;j<=NA;j++){
            double g=growth_product(h,n,d[j],s[j]);
            if(g>local){local=g;js=j;}
            d[j]*=factor[j];
        }
        if(G*local>peak){peak=G*local;imax=i;jmax=js;}
        if(i==0)lo=green_product(a,b,rho,-1,p,k)*local;
        if(i==NX)hi=green_product(a,b,rho,1,p,k)*local;
    }
    /* Interior log-interpolation error: x mesh <=.044, alpha=1/256.
       |G_xx|<=5*k. |T_xx|<=2.5*n, |T_aa|<=2.5*(28^2+2.5^2)*n. */
    const double cx=(5*k+2.5*n)*.044*.044/8.;
    const double ca=2.5*791*n/(8.*NA*NA);
    double sample=sqrt(max2(max2(peak,hi),lo));
    /* 1/(1-r/32)^32 >= exp(r) above the interpolation loss r. */
    double q=1./(1.-(cx+ca)/32.);
    for(int i=0;i<5;i++)q*=q;
    double eps=sample*q*(1.+0x1p-20)+0x1p-460;
    detail[0]=C;detail[1]=peak;detail[2]=lo;detail[3]=hi;
    detail[4]=imax;detail[5]=jmax;detail[6]=eps;detail[7]=cx+ca;
    if(!(eps<.01))return INFINITY;
    /* 2/(pi*sin(theta/2))*(log(b)+3) < 17 for b<=2^29. */
    return 17.*(1.+2.*C)*eps*(1.+0x1p-20);
}

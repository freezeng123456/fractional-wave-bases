/* Exact-integer polynomial cosine orbit on [512,2048].  See REAL.md. */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <fenv.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0 || ((-2>>1)!=-1)
#error "requires binary64 and arithmetic signed right shift"
#endif
typedef __int128 Z;
#define LIMIT (((Z)1)<<101)
#define LOWMASK ((UINT64_C(1)<<49)-1)

/* floor(v/(3*2^shift)).  Shift the numerator into [0,2^110)
   by adding a multiple of 3 and use two unsigned limb divisions. */
static inline Z div3pow(Z v,int shift){
    const Z bias=((Z)1)<<108;
    Z a=(v>>shift)+3*bias;
    uint64_t hi=(uint64_t)(a>>56), lo=(uint64_t)a & ((UINT64_C(1)<<56)-1);
    uint64_t q=hi/3, u=((hi-3*q)<<56)+lo;
    return (((Z)q)<<56)+(Z)(u/3)-bias;
}

/* c is n by 2 by m+1 in column major, initialized in layer zero.
   radius is 2 by (m+1) in row major. Both are disjoint. */
int poly84(int n,int m,const int32_t *ptr,const int32_t *idx,const double *a,
           double *c,double *radius) {
    volatile double tiny=DBL_MIN;
    if(n<1 || n>8192 || m<1 || m>512 || fegetround()!=FE_TONEAREST ||
       tiny*.5*2.!=tiny || ptr[0]!=0 || ptr[n]<n || ptr[n]>5*n)return 1;
    const int nnz=ptr[n];
    int *d=malloc(sizeof(int)*nnz);
    Z *work=malloc(sizeof(Z)*(2*n));
    int err=2;
    if(!d || !work)goto done;
    err=3;
    for(int i=0;i<n;i++){
        if(ptr[i+1]<=ptr[i] || ptr[i+1]>nnz || ptr[i+1]-ptr[i]>5)goto done;
        int sum=0, prev=-1, diag=0;
        for(int k=ptr[i];k<ptr[i+1];k++){
            const int j=idx[k];
            if(j<=prev || j>=n || !(fabs(a[k])<=2048. && a[k]==(int)a[k]))goto done;
            int x=(int)a[k];
            sum+=abs(x); prev=j;
            if(j==i)diag=x;
            d[k]=(j==i ? 1280:0)-x;
        }
        if(sum>2048 || diag<512)goto done;
    }
    double unit=0x1p-94*sqrt((double)n);
    err=4;
    for(int col=0;col<2;col++){
        Z *x=work,*y=work+n;
        double *out=c+n*col;
        for(int i=0;i<n;i++){
            if(!(fabs(out[i])<=1.))goto done;
            x[i]=(Z)(out[i]*0x1p94);
            y[i]=0;
        }
        radius[0]=0.;
        for(int l=1;l<=m;l++){
            out+=2*n;
            double discard=0.;
            for(int i=0;i<n;i++){
                Z v=0;
                for(int k=ptr[i];k<ptr[i+1];k++)v+=x[idx[k]]*d[k];
                Z z=div3pow(v,7+(l==1))-y[i];
                if(z<=-LIMIT || z>=LIMIT)goto done;
                y[i]=z;
                double hi=(double)(int64_t)(z>>49)*0x1p-45;
                double lo=(double)((uint64_t)z&LOWMASK)*0x1p-94;
                double r=hi+lo,t=r-hi,h=(hi-(r-t))+(lo-t);
                out[i]=r;
                discard=fma(h,h,discard);
            }
            radius[l]=(1.+0x1p-26)*(sqrt(discard)+unit*(1+l*(l+1)/2));
            Z *tmp=x; x=y; y=tmp;
        }
        radius+=m+1;
    }
    err=0;
done:
    free(d); free(work);
    return err;
}

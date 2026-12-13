/* C89. Candidate arithmetic only. Every returned field must pass direct81.
   Real SPD order from MMD is supplied by Python. Build exact symbolic fill
   once, and apply one complex symmetric LDL^T per independent time mode.
   No assumptions on numerical pivot quality enter the acceptance check. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>

typedef double complex z;
typedef struct { z a,b; } pair;
static inline pair submul(pair b,z s,pair a) {
    return (pair){b.a-s*a.a,b.b-s*a.b};
}
static inline pair scale(z s,pair a) {
    return (pair){s*a.a,s*a.b};
}

/* G is a packed strict upper triangular pattern. Propagate the later
   neighbours of pivot j to each of those neighbours. Include all entries
   of the original row in increasing order, even when numerically zero. */
int64_t symbolic89(int n,const int *p,const int *i,int *ptr) {
    int w=(n+63)/64;
    uint64_t *G=calloc(n*w,sizeof(uint64_t));
    if(!G)return -1;
    int64_t nb=0;
    ptr[0]=0;
    for(int j=0;j<n;++j){
        uint64_t *r=G+j*w;
        for(int m=p[j];m<p[j+1];++m) if(i[m]>j)r[i[m]>>6]|=UINT64_C(1)<<(i[m]&63);
        int k=1;
        for(int a=j>>6;a<w;++a){
            uint64_t t=r[a];
            while(t) {
                int b=__builtin_ctzll(t), l=64*a+b;
                t &= t-1;
                if(l<=j)continue;
                ++k;
                uint64_t *s=G+l*w;
                s[a]|=t;
                for(int c=a+1;c<w;++c)s[c]|=r[c];
            }
        }
        ptr[j+1]=ptr[j]+k;
        nb+=(int64_t)k*(k-1)/2;
    }
    free(G);
    return nb;
}

/* Generate the same fill using elimination tree parent links. Each pivot
   propagates its union to the earliest remaining neighbour. */
int pattern89(int n,const int *p,const int *i,const double *a,const int *ptr,
              int *row,double *val,int *dst) {
    int w=(n+63)/64;
    uint64_t *G=calloc(n*w,sizeof(uint64_t));
    if(!G)return -1;
    for(int j=0;j<n;++j){
        uint64_t *r=G+j*w;
        for(int m=p[j];m<p[j+1];++m)if(i[m]>=j)r[i[m]>>6]|=UINT64_C(1)<<(i[m]&63);
        int k=ptr[j],m=p[j];
        for(int a0=j>>6;a0<w;++a0){
            uint64_t t=r[a0];
            while(t){
                int b=__builtin_ctzll(t),l=64*a0+b;
                t &= t-1;
                if(l<j)continue;
                while(m<p[j+1] && i[m]<l)++m;
                if(k>=ptr[j+1]){ free(G); return -2; }
                row[k]=l; val[k]=m<p[j+1] && i[m]==l ? a[m] : 0.;
                if(k==ptr[j]+1){
                    uint64_t *s=G+l*w;
                    s[a0]|=t;
                    for(int c=a0+1;c<w;++c)s[c]|=r[c];
                }
                ++k;
            }
        }
        if(k!=ptr[j+1] || row[ptr[j]]!=j){free(G); return -3;}
    }
    free(G);
    for(int j=0;j<n;++j)for(int l=ptr[j]+1;l<ptr[j+1];++l){
        int col=row[l],b=ptr[col],e=ptr[col+1];
        for(int m=l;m<ptr[j+1];++m){
            while(b<e && row[b]<row[m])++b;
            if(b>=e || row[b]!=row[m])return -4;
            *dst++=b++;
        }
    }
    return 0;
}

static void factor(int n,const int *ptr,const int *row,const double *val,
                   const int *dst,z s,z *restrict a) {
    for(int k=0;k<ptr[n];++k)a[k]=val[k];
    for(int j=0;j<n;++j){
        int b=ptr[j],e=ptr[j+1];
        z r=1./(a[b]+s);
        a[b]=r;
        for(int l=b+1;l<e;++l){
            z x=a[l]*r;
            for(int m=l;m<e;++m)a[*dst++]-=x*a[m];
            a[l]=x;
        }
    }
}

static void solve(int n,const int *ptr,const int *row,const z *restrict a,pair *restrict X) {
    for(int j=0;j<n;++j){
        pair b=X[j];
        int l=ptr[j],e=ptr[j+1];
        for(int k=l+1;k<e;++k){
            int i=row[k];
            X[i]=submul(X[i],a[k],b);
        }
        X[j]=scale(a[l],b);
    }
    for(int j=n-1;j>=0;--j){
        pair b=X[j];
        int l=ptr[j],e=ptr[j+1];
        for(int k=l+1;k<e;++k)b=submul(b,a[k],X[row[k]]);
        X[j]=b;
    }
}

/* W[f,r,p] for p=0,1,2 combines the first three J-resolvents.
   Output shape (nf,3,2,2,n) in C order. */
int modes89(int n,int nf,const int *ptr,const int *row,const double *val,
            const int *dst,const int *perm,const double *B,const z *mu,const z *W,
            z *restrict table) {
    z *a=malloc(ptr[n]*sizeof(z));
    pair *X=malloc(6*n*sizeof(pair));
    if(!a || !X){free(a);free(X);return -1;}
    for(int f=0;f<nf;++f){
        z s=mu[f];
        factor(n,ptr,row,val,dst,s*s,a);
        for(int k=0;k<3;++k){
            pair *u=X+2*k*n,*v=u+n;
            if(k==0)for(int j=0;j<n;++j)u[j]=(pair){B[2*j],B[2*j+1]};
            else for(int j=0;j<n;++j)u[j]=submul(u[j-n],-s,u[j-2*n]);
            solve(n,ptr,row,a,u);
            if(k==0)for(int j=0;j<n;++j)v[j]=scale(s,u[j]);
            else for(int j=0;j<n;++j)v[j]=submul(scale(s,u[j]),1.,u[j-2*n]);
        }
        for(int r=0;r<3;++r){
            z p=W[(f*3+r)*3],q=W[(f*3+r)*3+1],t=W[(f*3+r)*3+2];
            for(int a0=0;a0<2;++a0){
                pair *U=X+a0*n,*V=U+2*n,*Y=V+2*n;
                z *A=table+((f*3+r)*2+a0)*2*n;
                for(int j=0;j<n;++j){
                    int i=perm[j];
                    A[i]=p*U[j].a+q*V[j].a+t*Y[j].a;
                    A[i+n]=p*U[j].b+q*V[j].b+t*Y[j].b;
                }
            }
        }
    }
    free(a); free(X);
    return 0;
}

/* Causal third-order transform for a variable grid. Columns of Y are
   packed for one real matrix product with the complex spatial table. */
void causal89(int N,int nf,int l,int e,const double *C,const z *g,const z *q,
              double *Y) {
    for(int f=l;f<e;++f){
        z a=0.,b=0.,c=0.,d=0.,r=0.,s=0.;
        for(int j=0;j<N;++j){
            z u=g[j*nf+f],v=q[j*nf+f];
            z x=u*a+2.*v*C[j],y=u*b+2.*v*C[j+N];
            z t=u*c-v*(x+a),w=u*d-v*(y+b);
            r=u*r-v*(c+t); s=u*s-v*(d+w);
            a=x;b=y;c=t;d=w;
            z vec[6]={a,b,c,d,r,s};
            double *out=Y+12*(j*nf+f);
            for(int k=0;k<6;++k){out[2*k]=creal(vec[k]);out[2*k+1]=-cimag(vec[k]);}
        }
    }
}

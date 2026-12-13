/* Certified real-pole wave orbit. See ORBIT.md for the contract. */
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "requires binary64 evaluation"
#endif

#define EPS 0x1p-53
#define GUARD 0x1p-35
#define TINY 0x1p-400

enum {
    LOW, HIGH, P, PL, V, VL, ACC, GOAL, R_NORM, ALLOW, T,
    MAX_TRIAL, MAX_ACCEPTED, MAX_STEP, MAX_OUTPUT, MAX_Z, FIRST_R,
    FIRST_GUARD, NSTAT
};

static inline int ieee(void) {
    volatile double tiny=DBL_MIN;
    volatile double half=0.5*tiny;
    return fegetround()==FE_TONEAREST && half+half==tiny;
}

static inline double two_sum(double a, double b, double *sum) {
    double s=a+b, v=s-a;
    *sum=s;
    return (a-(s-v))+(b-v);
}

static inline void add_product(double a, double b, double *hi, double *lo) {
    double p=a*b, pe=fma(a,b,-p);
    double e=two_sum(*hi,p,hi);
    *lo += pe+e;
}

int validate(int n, int nnz, int nstat, double upper, const int32_t *p, const int32_t *ix,
             const double *a, const double *b, double *s) {
    if (!ieee()) return -1;
    if (nstat!=NSTAT || p[0]!=0 || p[n]!=nnz) return -2;
    double bb=0;
    for (int i=0;i<n;++i) {
        if (p[i+1]<=p[i] || p[i+1]>nnz || p[i+1]-p[i]>5) return -2;
        double sum=0;
        for (int k=p[i];k<p[i+1];++k) {
            if ((unsigned)ix[k]>=(unsigned)n || !(fabs(a[k])<=0x1p28)
                || a[k]!=trunc(a[k])) return -2;
            sum += fabs(a[k]);
        }
        if (sum>upper) return -2;
        bb=fma(b[i],b[i],bb);
    }
    if (!(bb>=0x1p-81 && bb<=0x1p25)) return -3;
    s[V]=sqrt(bb);
    return 0;
}

/* Return 1 for a correction proposal. Re-enter with unchanged data and z.
 * Only the residual and its norm allowance are then needed from this first pass.
 * P+PL represents displacement divided by h. V+VL represents velocity.
 */
int step(int n, int j, int stride, double h, double next, double upper, double rate,
         const int32_t *ptr, const int32_t *ix, const double *a,
         double *w, double *U, double *Vout, double *err, double *s,
         const double *x, const double *z) {
    if (!ieee()) return -1;
    const double hh=h*h, he=fma(h,h,-hh), D=1+hh*upper;
    double *r=w, *rhs=w+stride, *p=w+2*stride, *pl=w+3*stride;
    double *v=w+4*stride, *vl=w+5*stride;
    double *un=U+j*n, *vn=Vout+j*n;
    double d, znorm=0;
    if (!z) {
        double xx=0, rr=0, bx=0;
        for (int i=0;i<n;++i) {
            double hi=0, lo=0;
            for (int k=ptr[i];k<ptr[i+1];++k)
                add_product(a[k],x[ix[k]],&hi,&lo);
            double y=hh*hi;
            double yl=fma(hh,lo,fma(he,hi,fma(hh,hi,-y)));
            double t;
            double e=two_sum(p[i],v[i],&t);
            e += two_sum(t,-x[i],&t);
            e += two_sum(t,-y,&t);
            e += (pl[i]+vl[i])-yl;
            r[i] = t+e;
            rr=fma(r[i],r[i],rr);
            xx=fma(x[i],x[i],xx);
            if (!j) bx=fma(v[i],x[i],bx);
        }
        if (!(xx<=0x1p64 && isfinite(rr))) return -4;
        const double xn=sqrt(xx), rn=sqrt(rr);
        s[T]=s[P]+s[V]+D*xn;
        s[R_NORM]=rn;
        s[ALLOW]=8*EPS*rn + 16384*EPS*EPS*s[T]+32*EPS*(s[PL]+s[VL])+TINY;
        d=rn+s[ALLOW];
        if (!j) {
            double dbx=GUARD*(fabs(bx)+s[V]*xn)+TINY;
            double inflated=(1+GUARD)*d;
            double lo=sqrt(fmax(0,bx-dbx))-inflated;
            double hi=sqrt(fmax(0,bx+dbx))+inflated;
            s[LOW]=(1-GUARD)*fmax(lo,s[V]/sqrt(D));
            s[HIGH]=(1+GUARD)*fmin(hi,s[V]);
            s[GOAL]=rate*s[LOW];
            s[FIRST_R]=inflated;
            s[FIRST_GUARD]=dbx;
        }
        s[MAX_TRIAL]=fmax(s[MAX_TRIAL],d);
        if (2*d+s[ACC]>(j+1)*s[GOAL]) return 1;
    } else {
        double zz=0, qq=0;
        for (int i=0;i<n;++i) {
            double t=0;
            for (int k=ptr[i];k<ptr[i+1];++k)
                t=fma(a[k],z[ix[k]],t);
            double q=fma(-hh,t,r[i]-z[i]);
            qq=fma(q,q,qq);
            zz=fma(z[i],z[i],zz);
        }
        if (!(zz<=0x1p64 && isfinite(qq))) return -4;
        znorm=sqrt(zz);
        d=s[ALLOW]+sqrt(qq)+32*EPS*(s[R_NORM]+D*znorm);
    }

    const double ratio=h/next, tail=fma(-ratio,next,h)/next;
    double p2=0, pl2=0, v2=0, vl2=0, vu2=0, out2=0;
    for (int i=0;i<n;++i) {
        const double zi=z ? z[i] : 0;
        un[i]=fma(h,x[i],h*zi);
        double out=fma(h,x[i],-un[i])+h*zi;
        out2=fma(out,out,out2);

        double yh;
        double yl=two_sum(x[i],-p[i],&yh);
        yl=(yl+zi)-pl[i];
        yl=two_sum(yh,yl,&yh);
        vn[i]=yh;
        vu2=fma(yl,yl,vu2);

        double ph,vh;
        double pe=two_sum(2*x[i],-p[i],&ph);
        pe=(pe+2*zi)-pl[i];
        pe=two_sum(ph,pe,&ph);
        double ve=two_sum(2*yh,-v[i],&vh);
        ve=(ve+2*yl)-vl[i];
        ve=two_sum(vh,ve,&vh);
        if (next!=h) {
            double a0=ph*ratio;
            pe=fma(ratio,pe,fma(tail,ph,fma(ratio,ph,-a0)));
            pe=two_sum(a0,pe,&ph);
        }
        p2=fma(ph,ph,p2);
        pl2=fma(pe,pe,pl2);
        v2=fma(vh,vh,v2);
        vl2=fma(ve,ve,vl2);
        p[i]=ph; pl[i]=pe;
        v[i]=vh; vl[i]=ve;
        rhs[i]=(ph+vh)+(pe+ve);
    }
    if (!(p2<=0x1p64 && pl2<=0x1p64 && v2<=0x1p64 && vl2<=0x1p64 &&
          isfinite(vu2) && isfinite(out2))) return -4;
    const double root=sqrt(upper);
    const double E=2048*EPS*EPS*s[T]+64*EPS*(znorm+s[PL]+s[VL])+TINY;
    const double dout=root*(sqrt(out2)+16*EPS*h*(EPS*s[T]+znorm))+sqrt(vu2)+E;
    const double local=2*d+(1+h*root)*E+TINY;
    err[j]=(1+GUARD)*(s[ACC]+d+dout+TINY);
    s[ACC]+=local;
    s[P]=sqrt(p2); s[PL]=sqrt(pl2);
    s[V]=sqrt(v2); s[VL]=sqrt(vl2);
    s[MAX_STEP]=fmax(s[MAX_STEP],local);
    s[MAX_ACCEPTED]=fmax(s[MAX_ACCEPTED],d);
    s[MAX_OUTPUT]=fmax(s[MAX_OUTPUT],dout);
    s[MAX_Z]=fmax(s[MAX_Z],znorm);
    if (!(isfinite(err[j]) && s[LOW]>0 && s[HIGH]>=s[LOW])) return -4;
    return 0;
}

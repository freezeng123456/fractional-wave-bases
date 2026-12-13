#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include "../../../outputs/WaveShift/hankel80.c"
_Static_assert(sizeof(Z)==2*sizeof(double) && offsetof(Z,b)==sizeof(double),"interleaved pair");
int main(void){
    const double half[]={1.,-1.,1.};
    const double pi=acos(-1.);
    for(int l=4;l<=65536;l*=2){
        Z* tab=malloc((l/2+1)*sizeof(Z));
        Z* tw=malloc((l/2)*sizeof(Z));
        Z* v=malloc(l*sizeof(Z));
        assert(tab&&tw&&v);
        for(int j=0;j<=l/2;j++)tab[j]=(Z){cos(pi*j/l),sin(pi*j/l)};
        for(int j=0;j<l/2;j++)tw[j]=(Z){cos(2*pi*j/l),-sin(2*pi*j/l)};
        assert(!fesetround(FE_UPWARD));
        assert(certificate80(l,3,half,1.,tab,tw,v)==-1);
        assert(!fesetround(FE_TONEAREST));
        assert(!certificate80(l,3,half,1.,tab,tw,v));
        for(int j=0;j<l;j++)assert(hypot(v[j].a-(j==1),v[j].b)<1e-13);
        free(tab);free(tw);free(v);
    }
    puts("15 power-of-two lengths passed and upward rounding refused");
}

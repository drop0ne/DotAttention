#include "dotattention.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

static double a[65536], b[65536], c[65536], u[65536];
static double out[65536], da[65536], db[65536], dc[65536];
static unsigned char mask[65536];
static da_matrix read_matrix(size_t r, size_t s, double *dst) {
    da_matrix x={r,s,r*s,dst};
    for (size_t i=0;i<x.count;++i) assert(scanf("%lf",dst+i)==1);
    return x;
}
static void emit(da_matrix x) {
    for (size_t i=0;i<x.count;++i) printf("%.17g ",x.data[i]);
}
static void reject(void) {
    double v=0,y=73;
    da_matrix x={1,1,1,&v}, z={1,1,1,&y};
    da_options o={1,0,0,NULL,0};
    da_matrix invalid[]={{1,1,0,&v},{1,1,1,NULL},{SIZE_MAX,2,1,&v},{0,1,0,&v}};
    for (size_t i=0;i<sizeof invalid/sizeof *invalid;++i) {
        assert(da_forward(invalid[i],x,x,o,z)==DA_INVALID);
        assert(da_backward(x,x,x,o,x,z,z,invalid[i])==DA_INVALID);
    }
    unsigned char bad=2;
    da_options opts[]={{0,0,0,NULL,0},{2,0,0,NULL,0},{1,2,0,NULL,0},
        {1,0,1,NULL,0},{1,1,2,NULL,0},{1,0,0,&bad,1},{1,0,0,NULL,1},{1,0,0,&bad,0}};
    for (size_t i=0;i<sizeof opts/sizeof *opts;++i)
        assert(da_forward(x,x,x,opts[i],z)==DA_INVALID);
    da_matrix big={2048,1,2048,a}, bo={2048,1,2048,out};
    assert(da_forward(big,big,big,o,bo)==DA_INVALID);
    v=NAN; assert(da_forward(x,x,x,o,z)==DA_INVALID);
    v=1e61; assert(da_forward(x,x,x,o,z)==DA_INVALID);
    assert(y==73);
}
int main(void) {
    reject();
    size_t n,m,d,w,h,past;
    int causal,use;
    while (scanf("%zu%zu%zu%zu%zu%d%zu%d",&n,&m,&d,&w,&h,&causal,&past,&use)==8) {
        assert(n && m && m<=65536 && n<=65536/m && d && w &&
               n<=65536/d && m<=65536/d && n<=65536/w && m<=65536/w);
        da_matrix q=read_matrix(n,d,a), k=read_matrix(m,d,b);
        da_matrix v=read_matrix(m,w,c), dy=read_matrix(n,w,u);
        if (use) for (size_t i=0;i<n*m;++i) assert(scanf("%hhu",mask+i)==1);
        da_options o={h,causal,past,use?mask:NULL,use?n*m:0};
        da_matrix y={n,w,n*w,out}, dq={n,d,n*d,da}, dk={m,d,m*d,db}, dv={m,w,m*w,dc};
        assert(da_forward(q,k,v,o,y)==DA_OK);
        assert(da_backward(q,k,v,o,dy,dq,dk,dv)==DA_OK);
        emit(y); emit(dq); emit(dk); emit(dv); puts("");
    }
}

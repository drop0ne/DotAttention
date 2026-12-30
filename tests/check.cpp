#include "dotattention.hpp"
#include <cassert>
#include <iomanip>
#include <iostream>
#include <limits>
namespace da = dotattention;
using da::Matrix;
using std::size_t;

static Matrix read_matrix(size_t r,size_t c) {
    Matrix a{r,c,std::vector<double>(r*c)};
    for (double& x:a.data) { std::cin>>x; assert(std::cin); }
    return a;
}
static void emit(const Matrix& a) {
    for (double x:a.data) std::cout<<x<<' ';
}
template<class F> static void reject(F call) {
    try { call(); } catch (const std::invalid_argument&) { return; }
    assert(false);
}
int main() {
    const Matrix x{1,1,{0}}, big{2048,1,std::vector<double>(2048)};
    for (const Matrix& bad:std::vector<Matrix>{{1,1,{}},{0,1,{}},{1,1,{NAN}},
            {1,1,{1e61}},{std::numeric_limits<size_t>::max(),2,{0}}}) {
        reject([&]{da::forward(x,bad,x);});
        reject([&]{da::backward(x,x,x,bad);});
    }
    for (auto o:std::vector<da::Options>{{0},{2},{1,false,1},{1,true,2},
                {1,false,0,{2}},{1,false,0,{1,1}}})
        reject([&]{da::forward(x,x,x,o);});
    reject([&]{da::forward(big,big,big);});
    std::cout<<std::setprecision(17);
    size_t n,m,d,w,h,past;
    bool causal,use;
    while (std::cin>>n>>m>>d>>w>>h>>causal>>past>>use) {
        assert(n && m && m<=65536 && n<=65536/m && d && w &&
               n<=65536/d && m<=65536/d && n<=65536/w && m<=65536/w);
        auto q=read_matrix(n,d), k=read_matrix(m,d);
        auto v=read_matrix(m,w), dy=read_matrix(n,w);
        da::Options o{h,causal,past};
        if (use) for (size_t i=0;i<n*m;++i) {
            unsigned int z; std::cin>>z; assert(std::cin && z<=1);
            o.mask.push_back(static_cast<unsigned char>(z));
        }
        emit(da::forward(q,k,v,o));
        auto g=da::backward(q,k,v,dy,o);
        emit(g.dq); emit(g.dk); emit(g.dv); std::cout<<'\n';
    }
}

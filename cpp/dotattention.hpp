#ifndef DOTATTENTION_HPP
#define DOTATTENTION_HPP
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace dotattention {
using std::size_t;
struct Matrix { size_t rows, cols; std::vector<double> data; };
struct Options {
    size_t heads = 1;
    bool causal = false;
    size_t past = 0;
    std::vector<unsigned char> mask{};
};
struct Gradients { Matrix dq, dk, dv; };

namespace detail {
struct Accumulator {
    double sum = 0, error = 0;
    void add(double x) {
        const double t = sum+x;
        error += std::abs(sum)>=std::abs(x) ? (sum-t)+x : (x-t)+sum;
        sum = t;
    }
    double value() const { return sum+error; }
};
inline bool valid(const Matrix& x) {
    return x.cols && x.rows && x.rows <= 65536 / x.cols &&
        x.data.size() == x.rows*x.cols &&
        std::all_of(x.data.begin(),x.data.end(),[](double a){return std::abs(a)<=1e60;});
}
inline Matrix zeros(size_t r, size_t c) { return {r,c,std::vector<double>(r*c)}; }

template<class Visit>
inline void rows(const Matrix& q, const Matrix& k, const Matrix& v,
                 const Options& o, Visit visit) {
    const size_t m = k.rows;
    const size_t d = q.cols/o.heads, w = v.cols/o.heads;
    const double scale = 1.0/std::sqrt(static_cast<double>(d));
    const double neg = -std::numeric_limits<double>::infinity();
    std::vector<double> p(m);
    for (size_t i=0; i<q.rows; ++i) {
        for (size_t h=0; h<o.heads; ++h) {
            const size_t a=i*q.cols+h*d, b=i*v.cols+h*w;
            std::fill(p.begin(),p.end(),neg);
            for (size_t j=0; j<m; ++j) {
                if ((o.causal && j>i+o.past) || (!o.mask.empty() && !o.mask[i*m+j])) continue;
                Accumulator dot;
                for (size_t t=0; t<d; ++t) dot.add(q.data[a+t]*k.data[j*k.cols+h*d+t]);
                p[j]=dot.value()*scale;
            }
            double peak=*std::max_element(p.begin(),p.end());
            if (peak==neg) continue;
            Accumulator sum;
            for (double& z:p) { z=std::exp(z-peak); sum.add(z); }
            for (double& z:p) z/=sum.value();
            visit(a,b,h,d,w,scale,p);
        }
    }
}

inline void validate(const Matrix& q,const Matrix& k,const Matrix& v,const Options& o) {
    if (!valid(q) || !valid(k) || !valid(v) || k.rows!=v.rows || q.cols!=k.cols ||
        q.rows>65536/v.cols || !o.heads || q.cols%o.heads || v.cols%o.heads ||
        q.rows>4194304/(q.cols+v.cols)/k.rows || o.past>k.rows || (!o.causal && o.past) ||
        (!o.mask.empty() && o.mask.size()!=q.rows*k.rows) ||
        std::any_of(o.mask.begin(),o.mask.end(),[](unsigned char z){return z>1;}))
        throw std::invalid_argument("invalid attention inputs");
}
} // namespace detail

inline Matrix forward(const Matrix& q,const Matrix& k,const Matrix& v,const Options& o={}) {
    detail::validate(q,k,v,o);
    Matrix y=detail::zeros(q.rows,v.cols);
    detail::rows(q,k,v,o,[&](size_t,size_t b,size_t h,size_t,size_t w,double,const auto& p){
        for (size_t t=0; t<w; ++t) {
            detail::Accumulator result;
            for (size_t j=0; j<p.size(); ++j) result.add(p[j]*v.data[j*v.cols+h*w+t]);
            y.data[b+t]=result.value();
        }
    });
    return y;
}

inline Gradients backward(const Matrix& q,const Matrix& k,const Matrix& v,
                          const Matrix& dy,const Options& o={}) {
    detail::validate(q,k,v,o);
    if (!detail::valid(dy) || dy.rows!=q.rows || dy.cols!=v.cols)
        throw std::invalid_argument("invalid upstream gradient");
    Gradients g{detail::zeros(q.rows,q.cols),detail::zeros(k.rows,k.cols),
                detail::zeros(v.rows,v.cols)};
    std::vector<double> dp(k.rows);
    detail::rows(q,k,v,o,[&](size_t a,size_t b,size_t h,size_t d,size_t w,
                              double scale,const auto& p){
        detail::Accumulator mean;
        size_t pivot=static_cast<size_t>(std::max_element(p.begin(),p.end())-p.begin());
        for (size_t j=0; j<p.size(); ++j) {
            detail::Accumulator delta;
            for (size_t t=0; t<w; ++t) {
                size_t c=j*v.cols+h*w+t;
                g.dv.data[c]+=p[j]*dy.data[b+t];
                delta.add((v.data[c]-v.data[pivot*v.cols+h*w+t])*dy.data[b+t]);
            }
            dp[j]=delta.value();
            mean.add(p[j]*dp[j]);
        }
        for (size_t j=0; j<p.size(); ++j) {
            double ds=scale*p[j]*(dp[j]-mean.value());
            for (size_t t=0; t<d; ++t) {
                size_t c=j*k.cols+h*d+t;
                g.dq.data[a+t]+=ds*(k.data[c]-k.data[pivot*k.cols+h*d+t]);
                g.dk.data[c]+=ds*q.data[a+t];
            }
        }
    });
    return g;
}
} // namespace dotattention
#endif

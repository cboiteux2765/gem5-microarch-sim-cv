#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef GEM5_ROI
#include <gem5/m5ops.h>
#endif

// Integer workloads: deterministic, exact checksums across architectures.
using U = uint32_t;
using V = std::vector<U>;
static volatile uint64_t sink = 0;

static void roi_begin() {
#ifdef GEM5_ROI
    m5_reset_stats(0, 0);
#endif
}
static void roi_end() {
#ifdef GEM5_ROI
    m5_dump_stats(0, 0);
#endif
}
static uint64_t checksum(const V& x) {
    uint64_t h = 14695981039346656037ULL;
    for (U v : x) { h ^= v; h *= 1099511628211ULL; }
    return h;
}
static V input(size_t n, U seed) {
    V a(n);
    for (U& x : a) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        x = seed & 255;
    }
    return a;
}
__attribute__((noinline)) static void matmul(const V& a, const V& b, V& c, size_t n, bool tiled) {
    std::fill(c.begin(), c.end(), 0);
    if (!tiled) {
        for (size_t i=0;i<n;++i)
            for (size_t j=0;j<n;++j) {
                U s=0;
                for (size_t k=0;k<n;++k) s += a[i*n+k]*b[k*n+j];
                c[i*n+j]=s;
            }
    } else {
        constexpr size_t B=16;
        for (size_t ii=0;ii<n;ii+=B)
            for (size_t kk=0;kk<n;kk+=B)
                for (size_t jj=0;jj<n;jj+=B)
                    for(size_t i=ii;i<std::min(ii+B,n);++i)
                        for(size_t k=kk;k<std::min(kk+B,n);++k) {
                            U av=a[i*n+k];
                            for(size_t j=jj;j<std::min(jj+B,n);++j)
                                c[i*n+j] += av*b[k*n+j];
                        }
    }
}
__attribute__((noinline)) static void convolution(const V& a, V& b, size_t n) {
    // 3x3 unnormalized Gaussian kernel, zero border.
    constexpr U w[3][3]={{1,2,1},{2,4,2},{1,2,1}};
    for(size_t i=1;i+1<n;++i)
        for(size_t j=1;j+1<n;++j) {
            U sum=0;
            for(size_t y=0;y<3;++y)
                for(size_t x=0;x<3;++x)
                    sum+=w[y][x]*a[(i+y-1)*n+j+x-1];
            b[i*n+j]=sum;
        }
}
__attribute__((noinline)) static void transpose(const V& a, V& b, size_t n, bool tiled) {
    size_t B=tiled?16:n;
    for(size_t ii=0;ii<n;ii+=B)
        for(size_t jj=0;jj<n;jj+=B)
            for(size_t i=ii;i<std::min(ii+B,n);++i)
                for(size_t j=jj;j<std::min(jj+B,n);++j)
                    b[j*n+i]=a[i*n+j];
}
__attribute__((noinline)) static uint64_t traverse(const V& a, size_t count) {
    // Dependent loads: latency rather than memory-level parallelism.
    U idx=0;
    for(size_t i=0;i<count;++i) idx=a[idx];
    return idx;
}
static size_t parse(const char* arg, size_t lo, size_t hi) {
    std::string s(arg); size_t pos=0;
    auto n=std::stoull(s,&pos);
    if(pos!=s.size() || n<lo || n>hi) throw std::invalid_argument("integer out of range");
    return static_cast<size_t>(n);
}
int main(int argc, char** argv) {
    try {
        if(argc!=4) { std::cerr<<"usage: bench KERNEL SIZE REPS\n"; return 2; }
        std::string k=argv[1]; size_t n=parse(argv[2],3,1024), reps=parse(argv[3],1,100);
        bool mm=k=="matmul" || k=="matmul_tiled";
        bool tr=k=="transpose" || k=="transpose_tiled";
        bool cv=k=="conv";
        bool ch=k=="chase";
        if (!mm && !tr && !cv && !ch) throw std::invalid_argument("unknown kernel");
        V a=input(n*n,12345), b=mm?input(n*n,54321):V{}, c(n*n,0);
        if(ch) {
            // Deterministic shuffled single cycle, independent of standard-library RNG.
            V p(n*n); for(size_t i=0;i<p.size();++i) p[i]=static_cast<U>(i);
            U rng=12345;
            for(size_t i=p.size()-1;i>0;--i) {
                rng^=rng<<13; rng^=rng>>17; rng^=rng<<5;
                std::swap(p[i],p[rng%(i+1)]);
            }
            for(size_t i=0;i<p.size();++i) a[p[i]]=p[(i+1)%p.size()];
        }
        uint64_t result=0;
        roi_begin();
        for(size_t r=0;r<reps;++r) {
            if(mm) matmul(a,b,c,n,k=="matmul_tiled");
            else if(tr) transpose(a,c,n,k=="transpose_tiled");
            else if(cv) convolution(a,c,n);
            else result=traverse(a,a.size()*4-1);
            // Compiler barrier prevents removal of repeated identical writes.
            asm volatile("" : : "g"(c.data()), "g"(result) : "memory");
        }
        roi_end();
        if(!ch) result=checksum(c);
        sink=result;
        std::cout<<"RESULT kernel="<<k<<" size="<<n<<" reps="<<reps<<" checksum="<<result<<"\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 2; }
}

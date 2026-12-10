#include "dense.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <stdexcept>
#include <string>
#include <cstdlib>
#include <cstdint>
#include <dlfcn.h>
namespace {
using C = cuDoubleComplex;
static_assert(sizeof(C) == sizeof(Z), "FP64 complex ABI");
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        int status = int(x);                                                                                 \
        if (status)                                                                                          \
            throw std::runtime_error(std::string(#x) + " failed: " + std::to_string(status));                \
    } while (0)
template <class T> struct Buffer {
    T *p = nullptr;
    size_t cap = 0;
    ~Buffer() { cudaFree(p); }
    void release() {
        CHECK(cudaFree(p));
        p = nullptr;
        cap = 0;
    }
    void reserve(size_t n) {
        if (n <= cap)
            return;
        CHECK(cudaFree(p));
        p = nullptr;
        cap = 0;
        CHECK(cudaMalloc(reinterpret_cast<void **>(&p), n * sizeof(T)));
        cap = n;
    }
};
struct Device {
    cublasHandle_t blas;
    cusolverDnHandle_t solver;
    cusolverDnParams_t params;
    Buffer<C> a, b, c, work;
    Buffer<int> piv, info;
    Buffer<int64_t> wide_piv;
    Buffer<unsigned char> generic_work;
    Buffer<unsigned char> irs_work;
    Buffer<C> irs_solution;
    Buffer<cuFloatComplex> refine_a,refine_rhs,refine_work;
    Buffer<C> refine_residual;
    Buffer<unsigned long long> refine_norm;
    Buffer<unsigned long long> refine_scale;
    Buffer<int> batch_error;
    bool batched=false;
    void* emulation_library=nullptr;
    cublasHandle_t emulation_blas=nullptr;
    decltype(&cublasZgemm) emulation_zgemm=nullptr;
    decltype(&cublasDestroy) emulation_destroy=nullptr;
    std::vector<unsigned char> host_work;
    Device() {
        CHECK(cublasCreate(&blas));
        CHECK(cusolverDnCreate(&solver));
        CHECK(cusolverDnCreateParams(&params));
        info.reserve(1);
    }
    ~Device() {
        if(emulation_blas)emulation_destroy(emulation_blas);
        if(emulation_library)dlclose(emulation_library);
        cusolverDnDestroyParams(params);
        cusolverDnDestroy(solver);
        cublasDestroy(blas);
    }
    cublasStatus_t zgemm(cublasOperation_t op_a,cublasOperation_t op_b,int m,int n,int k,
        const C* alpha,const C* a,int lda,const C* b,int ldb,const C* beta,C* c,int ldc){
        const char* path=std::getenv("IITM_CUBLAS13_PATH");
        if(!path)return cublasZgemm(blas,op_a,op_b,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);
        if(!emulation_library){
            emulation_library=dlopen(path,RTLD_NOW|RTLD_LOCAL|RTLD_DEEPBIND);
            if(!emulation_library)throw std::runtime_error(std::string("cuBLAS 13 load: ")+dlerror());
            auto create=reinterpret_cast<decltype(&cublasCreate)>(dlsym(emulation_library,"cublasCreate_v2"));
            emulation_destroy=reinterpret_cast<decltype(&cublasDestroy)>(dlsym(emulation_library,"cublasDestroy_v2"));
            emulation_zgemm=reinterpret_cast<decltype(&cublasZgemm)>(dlsym(emulation_library,"cublasZgemm_v2"));
            if(!create || !emulation_destroy || !emulation_zgemm)throw std::runtime_error("cuBLAS 13 entry point missing");
            CHECK(create(&emulation_blas));
        }
        return emulation_zgemm(emulation_blas,op_a,op_b,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc);
    }
    void upload(Buffer<C> &dev, const Matrix &mat) {
        dev.reserve(mat.a.size());
        CHECK(cudaMemcpy(dev.p, mat.a.data(), mat.a.size() * sizeof(C), cudaMemcpyHostToDevice));
    }
    void download(Matrix &mat, const Buffer<C> &dev) {
        CHECK(cudaMemcpy(mat.a.data(), dev.p, mat.a.size() * sizeof(C), cudaMemcpyDeviceToHost));
    }
    void check_info() {
        int v;
        CHECK(cudaMemcpy(&v, info.p, sizeof(v), cudaMemcpyDeviceToHost));
        if (v)
            throw std::runtime_error("CUDA LU info=" + std::to_string(v));
    }
};
Device &device() {
    static Device d;
    return d;
}
} // namespace
namespace {
__global__ void refine_norms(const C* a,size_t na,const C* b,size_t nb,unsigned long long* norms){
    const size_t index=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(index<na){const double v=isfinite(a[index].x)&&isfinite(a[index].y)?fmax(fabs(a[index].x),fabs(a[index].y)):INFINITY;atomicMax(norms,(unsigned long long)__double_as_longlong(v));}
    if(index<nb){const double v=isfinite(b[index].x)&&isfinite(b[index].y)?fmax(fabs(b[index].x),fabs(b[index].y)):INFINITY;atomicMax(norms+1,(unsigned long long)__double_as_longlong(v));}
}
__global__ void refine_float(const C* input,cuFloatComplex* output,size_t count,double scale){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count)output[i]=make_cuFloatComplex(float(input[i].x*scale),float(input[i].y*scale));
}
__global__ void refine_double(const cuFloatComplex* input,C* output,size_t count,double scale,bool add){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count){C v=make_cuDoubleComplex(double(input[i].x)*scale,double(input[i].y)*scale);
        output[i]=add?cuCadd(output[i],v):v;}
}
void refine_max(Device& d,const C* a,size_t na,const C* b,size_t nb,double* maxima){
    d.refine_norm.reserve(2);CHECK(cudaMemset(d.refine_norm.p,0,2*sizeof(unsigned long long)));
    refine_norms<<<(std::max(na,nb)+255)/256,256>>>(a,na,b,nb,d.refine_norm.p);
    CHECK(cudaGetLastError());CHECK(cudaMemcpy(maxima,d.refine_norm.p,2*sizeof(double),cudaMemcpyDeviceToHost));
}
__global__ void refine_scaled_float(const C* input,cuFloatComplex* output,size_t count,const unsigned long long* norms,int which){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const double v=__longlong_as_double(norms[which]),scale=v>0?1./v:1.;
    if(i<count)output[i]=make_cuFloatComplex(float(input[i].x*scale),float(input[i].y*scale));
}
__global__ void refine_scaled_double(const cuFloatComplex* input,C* output,size_t count,const unsigned long long* norms,bool add){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const double a=__longlong_as_double(norms[0]),b=__longlong_as_double(norms[1]);
    const double scale=a>0?b/a:0;
    if(i<count){C v=make_cuDoubleComplex(double(input[i].x)*scale,double(input[i].y)*scale);output[i]=add?cuCadd(output[i],v):v;}
}
__global__ void refine_check(const unsigned long long* scale,const unsigned long long* residual,const int* info,int* error){
    if(threadIdx.x || blockIdx.x)return;
    const double a=__longlong_as_double(scale[0]),b=__longlong_as_double(scale[1]),r=__longlong_as_double(residual[1]);
    if(!(a>0) || !isfinite(a) || !isfinite(b) || !isfinite(r) || r>1e-12*b)atomicOr(error,4);
    if(*info)atomicOr(error,2);
}
__global__ void refine_info(const int* info,int* error){if(!threadIdx.x && !blockIdx.x && *info)atomicOr(error,2);}
void batched_factor(Device& d,Buffer<C>& den,Buffer<C>& rhs,int n,int columns){
    const size_t na=size_t(n)*n,nb=size_t(n)*columns;
    d.refine_scale.reserve(2);d.refine_norm.reserve(2);d.refine_a.reserve(na);d.refine_rhs.reserve(nb);
    d.irs_solution.reserve(nb);d.refine_residual.reserve(nb);d.piv.reserve(n);
    CHECK(cudaMemsetAsync(d.refine_scale.p,0,2*sizeof(unsigned long long)));
    refine_norms<<<(std::max(na,nb)+255)/256,256>>>(den.p,na,rhs.p,nb,d.refine_scale.p);
    refine_scaled_float<<<(na+255)/256,256>>>(den.p,d.refine_a.p,na,d.refine_scale.p,0);
    refine_scaled_float<<<(nb+255)/256,256>>>(rhs.p,d.refine_rhs.p,nb,d.refine_scale.p,1);
    CHECK(cudaGetLastError());int work=0;
    CHECK(cusolverDnCgetrf_bufferSize(d.solver,n,n,d.refine_a.p,n,&work));d.refine_work.reserve(work);
    CHECK(cusolverDnCgetrf(d.solver,n,n,d.refine_a.p,n,d.refine_work.p,d.piv.p,d.info.p));
    refine_info<<<1,1>>>(d.info.p,d.batch_error.p);
    CHECK(cusolverDnCgetrs(d.solver,CUBLAS_OP_N,n,columns,d.refine_a.p,n,d.piv.p,d.refine_rhs.p,n,d.info.p));
    refine_info<<<1,1>>>(d.info.p,d.batch_error.p);
    refine_scaled_double<<<(nb+255)/256,256>>>(d.refine_rhs.p,d.irs_solution.p,nb,d.refine_scale.p,false);
    const C minus=make_cuDoubleComplex(-1,0),one=make_cuDoubleComplex(1,0);
    for(int iteration=0;iteration<4;++iteration){
        CHECK(cudaMemcpyAsync(d.refine_residual.p,rhs.p,nb*sizeof(C),cudaMemcpyDeviceToDevice));
        CHECK(d.zgemm(CUBLAS_OP_N,CUBLAS_OP_N,n,columns,n,&minus,den.p,n,d.irs_solution.p,n,&one,d.refine_residual.p,n));
        if(iteration==3){
            CHECK(cudaMemsetAsync(d.refine_norm.p,0,2*sizeof(unsigned long long)));
            refine_norms<<<(nb+255)/256,256>>>(rhs.p,nb,d.refine_residual.p,nb,d.refine_norm.p);
            refine_check<<<1,1>>>(d.refine_scale.p,d.refine_norm.p,d.info.p,d.batch_error.p);
            break;
        }
        refine_scaled_float<<<(nb+255)/256,256>>>(d.refine_residual.p,d.refine_rhs.p,nb,d.refine_scale.p,1);
        CHECK(cusolverDnCgetrs(d.solver,CUBLAS_OP_N,n,columns,d.refine_a.p,n,d.piv.p,d.refine_rhs.p,n,d.info.p));
        refine_info<<<1,1>>>(d.info.p,d.batch_error.p);
        refine_scaled_double<<<(nb+255)/256,256>>>(d.refine_rhs.p,d.irs_solution.p,nb,d.refine_scale.p,true);
    }
    CHECK(cudaGetLastError());std::swap(rhs.p,d.irs_solution.p);std::swap(rhs.cap,d.irs_solution.cap);
}
void factor_solve(Device &d, Buffer<C> &den, Buffer<C> &rhs, int n, int columns) {
    if(d.batched && std::getenv("IITM_CUDA_IRS")){batched_factor(d,den,rhs,n,columns);return;}
    if(std::getenv("IITM_CUDA_IRS") && !std::getenv("IITM_CUDA_VENDOR_IRS")) {
        const size_t na=size_t(n)*n,nb=size_t(n)*columns;
        double scale[2];refine_max(d,den.p,na,rhs.p,nb,scale);
        if(scale[1]==0){CHECK(cudaMemset(rhs.p,0,nb*sizeof(C)));return;}
        if(!(scale[0]>0 && std::isfinite(scale[0]) && std::isfinite(scale[1])))
            throw std::runtime_error("invalid CUDA refinement input norm");
        d.refine_a.reserve(na);d.refine_rhs.reserve(nb);d.piv.reserve(n);
        d.irs_solution.reserve(nb);d.refine_residual.reserve(nb);
        refine_float<<<(na+255)/256,256>>>(den.p,d.refine_a.p,na,1./scale[0]);
        refine_float<<<(nb+255)/256,256>>>(rhs.p,d.refine_rhs.p,nb,1./scale[1]);
        CHECK(cudaGetLastError());int work=0;
        CHECK(cusolverDnCgetrf_bufferSize(d.solver,n,n,d.refine_a.p,n,&work));d.refine_work.reserve(work);
        CHECK(cusolverDnCgetrf(d.solver,n,n,d.refine_a.p,n,d.refine_work.p,d.piv.p,d.info.p));d.check_info();
        CHECK(cusolverDnCgetrs(d.solver,CUBLAS_OP_N,n,columns,d.refine_a.p,n,d.piv.p,d.refine_rhs.p,n,d.info.p));
        refine_double<<<(nb+255)/256,256>>>(d.refine_rhs.p,d.irs_solution.p,nb,scale[1]/scale[0],false);
        CHECK(cudaGetLastError());
        const C minus=make_cuDoubleComplex(-1,0),one=make_cuDoubleComplex(1,0);
        for(int iteration=0;iteration<5;++iteration){
            CHECK(cudaMemcpy(d.refine_residual.p,rhs.p,nb*sizeof(C),cudaMemcpyDeviceToDevice));
            CHECK(d.zgemm(CUBLAS_OP_N,CUBLAS_OP_N,n,columns,n,&minus,den.p,n,
                             d.irs_solution.p,n,&one,d.refine_residual.p,n));
            double residual[2];refine_max(d,rhs.p,nb,d.refine_residual.p,nb,residual);
            if(std::isfinite(residual[1]) && residual[1]<=1e-12*residual[0]){
                d.check_info();std::swap(rhs.p,d.irs_solution.p);std::swap(rhs.cap,d.irs_solution.cap);return;
            }
            refine_float<<<(nb+255)/256,256>>>(d.refine_residual.p,d.refine_rhs.p,nb,1./scale[1]);
            CHECK(cudaGetLastError());
            CHECK(cusolverDnCgetrs(d.solver,CUBLAS_OP_N,n,columns,d.refine_a.p,n,d.piv.p,d.refine_rhs.p,n,d.info.p));
            refine_double<<<(nb+255)/256,256>>>(d.refine_rhs.p,d.irs_solution.p,nb,scale[1]/scale[0],true);
            CHECK(cudaGetLastError());
        }
        throw std::runtime_error("CUDA refinement did not reach relative residual 1e-12; resume this block on CPU");
    }
    if(std::getenv("IITM_CUDA_VENDOR_IRS")) {
        d.piv.reserve(n);d.irs_solution.reserve(size_t(n)*columns);
        size_t bytes=0;
        CHECK(cusolverDnZCgesv_bufferSize(d.solver,n,columns,den.p,n,d.piv.p,rhs.p,n,
                                        d.irs_solution.p,n,nullptr,&bytes));
        d.irs_work.reserve(bytes);int iterations=0;
        CHECK(cusolverDnZCgesv(d.solver,n,columns,den.p,n,d.piv.p,rhs.p,n,
                              d.irs_solution.p,n,d.irs_work.p,bytes,&iterations,d.info.p));
        d.check_info();
        std::swap(rhs.p,d.irs_solution.p);std::swap(rhs.cap,d.irs_solution.cap);
        return;
    }
    if (!std::getenv("IITM_CUDA_LEGACY_LU")) {
        size_t dev_bytes=0,host_bytes=0;
        d.wide_piv.reserve(n);
        CHECK(cusolverDnXgetrf_bufferSize(d.solver,d.params,n,n,CUDA_C_64F,den.p,n,CUDA_C_64F,
                                        &dev_bytes,&host_bytes));
        d.generic_work.reserve(dev_bytes);
        if(d.host_work.size()<host_bytes)d.host_work.resize(host_bytes);
        CHECK(cusolverDnXgetrf(d.solver,d.params,n,n,CUDA_C_64F,den.p,n,d.wide_piv.p,CUDA_C_64F,
                              d.generic_work.p,dev_bytes,d.host_work.data(),host_bytes,d.info.p));
        d.check_info();
        CHECK(cusolverDnXgetrs(d.solver,d.params,CUBLAS_OP_N,n,columns,CUDA_C_64F,den.p,n,
                              d.wide_piv.p,CUDA_C_64F,rhs.p,n,d.info.p));
        d.check_info();
        return;
    }
    int work = 0;
    d.piv.reserve(n);
    CHECK(cusolverDnZgetrf_bufferSize(d.solver, n, n, den.p, n, &work));
    d.work.reserve(work);
    CHECK(cusolverDnZgetrf(d.solver, n, n, den.p, n, d.work.p, d.piv.p, d.info.p));
    d.check_info();
    CHECK(cusolverDnZgetrs(d.solver, CUBLAS_OP_N, n, columns, den.p, n, d.piv.p, rhs.p, n, d.info.p));
    d.check_info();
}
void multiply(Device &d, int n, const Buffer<C> &a, const Buffer<C> &b, Buffer<C> &c, double alpha,
              double beta) {
    C x = make_cuDoubleComplex(alpha, 0), y = make_cuDoubleComplex(beta, 0);
    CHECK(d.zgemm(CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &x, a.p, n, b.p, n, &y, c.p, n));
}
__global__ void identity(C *out, int n) {
    for (size_t i = blockDim.x * blockIdx.x + threadIdx.x; i < size_t(n) * n;
         i += size_t(blockDim.x) * gridDim.x)
        out[i] = make_cuDoubleComplex((i % (n + 1)) == 0 ? 1. : 0., 0.);
}
} // namespace
void cuda_solve(Matrix &a, Matrix &rhs) {
    auto &d = device();
    d.batched=false;
    d.upload(d.a, a);
    d.upload(d.b, rhs);
    factor_solve(d, d.a, d.b, a.n, rhs.columns());
    d.download(rhs, d.b);
}
// Keep the second solve and its three products on the device. Only three
// matrix buffers are needed: each dead factor is reused for the next input.
void cuda_update(Matrix &T, const Matrix &hh, const Matrix &jh, const Matrix &hj, const Matrix &jj) {
    auto &d = device();
    d.batched=false;
    int n = T.n;
    d.upload(d.a, T);
    d.upload(d.b, hh);
    d.c.reserve(T.a.size());
    identity<<<256, 256>>>(d.c.p, n);
    CHECK(cudaGetLastError());
    multiply(d, n, d.a, d.b, d.c, -1., 1.);
    factor_solve(d, d.c, d.a, n, n);
    d.upload(d.b, jh);
    multiply(d, n, d.b, d.a, d.c, 1., 0.);
    d.upload(d.a, hj);
    d.upload(d.b, jj);
    multiply(d, n, d.c, d.a, d.b, 1., 1.);
    d.download(T, d.b);
}

#include "mesh_cuda_kernels.inc"
#include "fast_cuda.hpp"
#include <cstdlib>
namespace {
using F = cuFloatComplex;
__device__ F fc(float x, float y = 0) { return make_cuFloatComplex(x, y); }
__device__ F add(F x, F y) { return cuCaddf(x, y); }
__device__ F sub(F x, F y) { return cuCsubf(x, y); }
__device__ F mul(F x, F y) { return cuCmulf(x, y); }
__device__ F times_i(F x) { return fc(-x.y, x.x); }
__device__ double warp_sum(double x) {
    for (int delta = 16; delta; delta /= 2)
        x += __shfl_down_sync(0xffffffffu, x, delta);
    return x;
}
__device__ void store_pair(int i, int j, const ShellMode &a, const ShellMode &b, int k, F v0, F v1,
                           F *den, F *rhs, F *vh) {
    for (int h = 0; h <= a.pol; h++) {
        F v = h ? v1 : v0;
        int row = a.off + h;
        rhs[row + k * j] = h <= b.pol ? mul(v, fc(b.j[h])) : fc(0);
        vh[row + k * j] = h <= b.pol ? mul(v, fc(b.hr[h], b.hi[h])) : fc(0);
        for (int c = 0; c <= b.pol; c++)
            den[row + k * (b.off + c)] =
                sub(fc(i == j && h == c), mul(v, fc(b.gr[2 * h + c], b.gi[2 * h + c])));
    }
}
__global__ void assemble(const ShellMode *modes, int n, int k, int eigen, const double *pi, const double *tau,
                         const double *ang, const double *f, int nt, int begin, int end, double material, double inv_eps, F *den,
                         F *rhs, F *vh) {
    // For real material the tangential coupling is Hermitian and the
    // radial coupling is real symmetric, also in the mirror eigenbasis.
    const size_t pair = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (pair >= size_t(n) * (n + 1) / 2)
        return;
    const int lane = threadIdx.x % 32;
    const int j = int(sqrt(2. * double(pair) + .25) - .5);
    const int i = int(pair - size_t(j) * (j + 1) / 2);
    const auto &a = modes[i], &b = modes[j];
    double tang = 0, rad = 0;
    int terms = (eigen && a.m && b.m) ? 2 : 1;
    for (int u = 0; u < terms; u++) {
        const double *weight = f + (abs(u ? a.m + b.m : a.m - b.m) / 6) * nt;
        int ia = a.index * nt, ib = (u ? b.mirror : b.index) * nt;
        double v = 0, w = 0;
        // Preserve the original warp reduction order while skipping zero weights.
        const int first = weight == f ? 0 : (begin / 32) * 32;
        const int last = weight == f ? nt : end;
        for (int q = first + lane; q < last; q += 32) {
            double pp = pi[ia + q], tt = tau[ia + q];
            v += weight[q] *
                 (a.pol == b.pol ? pp * pi[ib + q] + tt * tau[ib + q] : pp * tau[ib + q] + tt * pi[ib + q]);
            if (a.pol && b.pol)
                w += weight[q] * ang[ia + q] * ang[ib + q];
        }
        double sign = u ? (b.pol ? -eigen : eigen) : 1.;
        tang += sign * v;
        rad += sign * w;
    }
    tang = warp_sum(tang);
    rad = warp_sum(rad);
    if (lane)
        return;
    double factor = material * a.norm * b.norm;
    if (eigen && ((a.m == 0) != (b.m == 0)))
        factor *= 1.4142135623730950488;
    F v0 = a.pol == b.pol ? fc(factor * tang) : fc(0, (a.pol ? 1 : -1) * factor * tang);
    F v1 = fc(factor * rad * a.angular_momentum * b.angular_momentum * inv_eps);
    store_pair(i, j, a, b, k, v0, v1, den, rhs, vh);
    if (i != j)
        store_pair(j, i, b, a, k, cuConjf(v0), v1, den, rhs, vh);
}
__global__ void scaled_input(const C *input, F *out, const ShellMode *modes, int n) {
    int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= n * n)
        return;
    double s = modes[ij % n].scale, ss = modes[ij / n].scale;
    out[ij] = fc(input[ij].x * s * ss, input[ij].y * s * ss);
}
__global__ void dress(F *den, F *rhs, const F *feedback, const ShellMode *modes, int k, int n, int first = 0) {
    int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= k * n)
        return;
    int row = ij % k, j = ij / k;
    const auto &m = modes[first + j];
    F v = feedback[ij];
    rhs[ij] = add(rhs[ij], v);
    for (int c = 0; c <= m.pol; c++) {
        int id = row + k * (m.off + c);
        den[id] = sub(den[id], times_i(mul(v, fc(m.hr[c], m.hi[c]))));
    }
}
__global__ void contract(const F *x, F *hj, F *jj, const ShellMode *modes, int k, int n, int columns) {
    int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= n * columns)
        return;
    int i = ij % n, j = ij / n;
    const auto &m = modes[i];
    F hv = fc(0), jv = fc(0);
    for (int h = 0; h <= m.pol; h++) {
        F z = x[m.off + h + k * j];
        hv = add(hv, mul(fc(m.hr[h], m.hi[h]), z));
        jv = add(jv, mul(fc(m.j[h]), z));
    }
    hj[ij] = times_i(hv);
    jj[ij] = times_i(jv);
}
__global__ void accumulate(C *output, const F *delta, const ShellMode *modes, int n, int *invalid) {
    int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= n * n)
        return;
    double inv = (1. / modes[ij % n].scale) / modes[ij / n].scale;
    output[ij].x += delta[ij].x * inv;
    output[ij].y += delta[ij].y * inv;
    if (!isfinite(output[ij].x) || !isfinite(output[ij].y))
        atomicExch(invalid, 1);
}
template <class T> void upload_array(Buffer<T> &b, const std::vector<T> &v) {
    b.reserve(v.size());
    CHECK(cudaMemcpy(b.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}
struct ShellStorage {
    Buffer<ShellMode> modes;
    Buffer<C> mirror_matrix;
    Buffer<int> invalid;
    Buffer<double> pi, tau, angular, f, nodes;
    Buffer<int> first_row;
    Buffer<F> den, rhs, vh, feedback, t, work;
    void gemm(int m, int n, int k, const F *a, const F *b, F *c, float beta) {
        F x = make_cuFloatComplex(1, 0), y = make_cuFloatComplex(beta, 0);
        static const bool tf32 = [] {
            const char *setting = std::getenv("IITM_CUDA_TF32_PRODUCTS");
            return setting && std::string(setting) == "1";
        }();
        if (tf32) {
            CHECK(cublasGemmEx(device().blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                               &x, a, CUDA_C_32F, m, b, CUDA_C_32F, k, &y, c, CUDA_C_32F, m,
                               CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT));
            return;
        }
        static const bool three_products = [] {
            const char *setting = std::getenv("IITM_CUDA_3M_PRODUCTS");
            return setting && std::string(setting) == "1";
        }();
        if (three_products) {
            CHECK(cublasCgemm3m(device().blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                                &x, a, m, b, k, &y, c, m));
            return;
        }
        CHECK(cublasCgemm(device().blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &x, a, m, b, k, &y, c, m));
    }
};
ShellStorage &shell_storage() {
    static ShellStorage storage;
    return storage;
}
// One thread advances a fixed (m, theta) pair through all spherical degrees.
__global__ void angular_grid(const double *nodes, const int *first_row, int order, int sector,
                             int half, int m0, double *d, double *pi, double *tau) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= half) return;
    const int m = m0 + 6*int(blockIdx.y), k = abs(m);
    const double x = nodes[t], sine = sqrt((1.-x)*(1.+x));
    double v = (m < 0 && k % 2) ? -1. : 1., prev = 0.;
    for (int h = 1; h <= k; ++h)
        v *= sine * sqrt((2.*h-1)/(2*h));
    for (int l = k; l <= order; ++l) {
        const double sm = sqrt(double(l*l-k*k));
        if (l > 0) {
            const int first_m = -l + (sector+l)%6;
            const size_t idx = size_t(first_row[l]+(m-first_m)/6)*half+t;
            if (sine != 0.) {
                d[idx] = v;
                pi[idx] = m*v/sine;
                tau[idx] = (l*x*v-sm*prev)/sine;
            } else {
                const double parity = x < 0 && l%2 ? -1. : 1.;
                const double ratio = k == 1 ? .5*sqrt(double(l*(l+1))) *
                                              (m < 0 ? -1. : 1.)*parity*x : 0.;
                d[idx] = k ? 0. : parity;
                pi[idx] = m*ratio;
                tau[idx] = x*ratio;
            }
        }
        const double next = ((2*l+1)*x*v-sm*prev)/sqrt(double((l+1)*(l+1)-k*k));
        prev = v;
        v = next;
    }
}
// Keep one LU on the GPU. Stage the initial and dressed RHS in host RAM.
void tiled_shell(ShellStorage &s, Matrix &t, const std::vector<ShellMode> &modes, int k,
                 int eigen, int nt, int begin, int end, double material, double inv_eps, int tile) {
    auto &d = device();
    const int n = t.n;
    tile = std::min(tile, n);
    const size_t kn = size_t(k) * n, nn = size_t(n) * n;
    std::vector<F> rhs(kn), panel(size_t(n) * tile);
    s.rhs.reserve(kn);
    s.vh.reserve(kn);
    assemble<<<(size_t(n) * (n + 1) / 2 + 3) / 4, 128>>>(
        s.modes.p, n, k, eigen, s.pi.p, s.tau.p, s.angular.p, s.f.p, nt, begin, end, material, inv_eps,
        s.den.p, s.rhs.p, s.vh.p);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(rhs.data(), s.rhs.p, kn * sizeof(F), cudaMemcpyDeviceToHost));
    s.rhs.release();
    auto upload_scaled = [&]() {
        s.t.reserve(nn);
        for (int first = 0; first < n; first += tile) {
            int count = std::min(tile, n - first);
#pragma omp parallel for schedule(static)
            for (int j = 0; j < count; ++j)
                for (int i = 0; i < n; ++i) {
                    Z z = t(i, first + j) * modes[i].scale * modes[first + j].scale;
                    panel[size_t(j) * n + i] = make_cuFloatComplex(z.real(), z.imag());
                }
            CHECK(cudaMemcpy(s.t.p + size_t(first) * n, panel.data(), size_t(count) * n * sizeof(F),
                             cudaMemcpyHostToDevice));
        }
    };
    upload_scaled();
    s.rhs.reserve(size_t(k) * tile);
    s.feedback.reserve(size_t(k) * tile);
    for (int first = 0; first < n; first += tile) {
        int count = std::min(tile, n - first);
        size_t bytes = size_t(k) * count * sizeof(F);
        F *host = rhs.data() + size_t(first) * k;
        CHECK(cudaMemcpy(s.rhs.p, host, bytes, cudaMemcpyHostToDevice));
        s.gemm(k, count, n, s.vh.p, s.t.p + size_t(first) * n, s.feedback.p, 0);
        dress<<<(k * count + 255) / 256, 256>>>(s.den.p, s.rhs.p, s.feedback.p, s.modes.p, k, count, first);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(host, s.rhs.p, bytes, cudaMemcpyDeviceToHost));
    }
    s.vh.release();
    int lwork = 0;
    CHECK(cusolverDnCgetrf_bufferSize(d.solver, k, k, s.den.p, k, &lwork));
    size_t free_bytes, total_bytes;
    CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const bool reload = free_bytes < size_t(lwork) * sizeof(F) + (size_t(512) << 20);
    if (reload)
        s.t.release();
    s.work.reserve(lwork);
    d.piv.reserve(k);
    CHECK(cusolverDnCgetrf(d.solver, k, k, s.den.p, k, s.work.p, d.piv.p, d.info.p));
    d.check_info();
    s.work.release();
    if (reload)
        upload_scaled();
    s.vh.reserve(size_t(n) * tile);
    for (int first = 0; first < n; first += tile) {
        int count = std::min(tile, n - first);
        CHECK(cudaMemcpy(s.rhs.p, rhs.data() + size_t(first) * k, size_t(count) * k * sizeof(F),
                         cudaMemcpyHostToDevice));
        CHECK(cusolverDnCgetrs(d.solver, CUBLAS_OP_N, k, count, s.den.p, k, d.piv.p, s.rhs.p, k, d.info.p));
        d.check_info();
        contract<<<(n * count + 255) / 256, 256>>>(s.rhs.p, s.vh.p, s.feedback.p, s.modes.p, k, n, count);
        CHECK(cudaGetLastError());
        s.gemm(n, count, n, s.t.p, s.vh.p, s.feedback.p, 1);
        CHECK(cudaMemcpy(panel.data(), s.feedback.p, size_t(count) * n * sizeof(F), cudaMemcpyDeviceToHost));
#pragma omp parallel for schedule(static)
        for (int j = 0; j < count; ++j)
            for (int i = 0; i < n; ++i) {
                F z = panel[size_t(j) * n + i];
                t(i, first + j) += Z(z.x, z.y) * ((1. / modes[i].scale) / modes[first + j].scale);
            }
    }
    // The following layer needs two full assembly buffers again.
    s.t.release();
    s.feedback.release();
}
} // namespace
void cuda_prepare_angular(const std::vector<double> &x, int order, int sector, int rows, bool first_layer) {
    auto &s = shell_storage();
    const int half = int(x.size())/2;
    if (first_layer) {
        std::vector<int> offsets(order+1);
        int count = 0;
        for (int l = 1; l <= order; ++l) {
            offsets[l] = count;
            const int first_m = -l+(sector+l)%6;
            if (first_m <= l) count += (l-first_m)/6+1;
        }
        if (count != rows) throw std::runtime_error("inconsistent angular mode ordering");
        upload_array(s.first_row, offsets);
    }
    const size_t length = size_t(rows)*half;
    s.angular.reserve(length);
    s.pi.reserve(length);
    s.tau.reserve(length);
    s.nodes.reserve(half);
    CHECK(cudaMemcpy(s.nodes.p, x.data(), half*sizeof(double), cudaMemcpyHostToDevice));
    const int m0 = -order+(sector+order)%6;
    if (m0 > order) return;
    angular_grid<<<dim3((half+63)/64,(order-m0)/6+1),64>>>(s.nodes.p, s.first_row.p, order, sector, half,
                                                           m0, s.angular.p, s.pi.p, s.tau.p);
    CHECK(cudaGetLastError());
}
bool cuda_shell_action(Matrix &t, const std::vector<ShellMode> &modes, int k, int eigen,
                       const std::vector<double> &pi, const std::vector<double> &tau,
                       const std::vector<double> &angular, const std::vector<double> &f, int nt, int begin, int end,
                       double material, double inv_eps, bool resident, bool first_layer, bool checkpoint, bool reuse_angles) {
    auto &s = shell_storage();
    auto &d = device();
    int n = t.n;
    upload_array(s.modes, modes);
    if (!reuse_angles) {
        if (!pi.empty()) {
            upload_array(s.pi, pi);
            upload_array(s.tau, tau);
            upload_array(s.angular, angular);
        }
        upload_array(s.f, f);
    }
    s.den.reserve(size_t(k) * k);
    const char *tile_setting = std::getenv("IITM_CUDA_TILE");
    if (tile_setting || n > 16000) {
        const int tile = tile_setting ? std::stoi(tile_setting) : 256;
        if (tile < 1)
            throw std::invalid_argument("IITM_CUDA_TILE must be positive");
        tiled_shell(s, t, modes, k, eigen, nt, begin, end, material, inv_eps, tile);
        return true;
    }
    s.rhs.reserve(size_t(k) * n);
    s.vh.reserve(size_t(k) * n);
    s.feedback.reserve(size_t(k) * n);
    s.t.reserve(size_t(n) * n);
    auto &matrix = resident && eigen < 0 ? s.mirror_matrix : d.a;
    if (!resident || first_layer)
        d.upload(matrix, t);
    s.invalid.reserve(1);
    CHECK(cudaMemset(s.invalid.p, 0, sizeof(int)));
    scaled_input<<<(n * n + 255) / 256, 256>>>(matrix.p, s.t.p, s.modes.p, n);
    assemble<<<(size_t(n) * (n + 1) / 2 + 3) / 4, 128>>>(s.modes.p, n, k, eigen, s.pi.p, s.tau.p, s.angular.p, s.f.p, nt, begin, end,
                                       material, inv_eps, s.den.p, s.rhs.p, s.vh.p);
    CHECK(cudaGetLastError());
    s.gemm(k, n, n, s.vh.p, s.t.p, s.feedback.p, 0);
    dress<<<(k * n + 255) / 256, 256>>>(s.den.p, s.rhs.p, s.feedback.p, s.modes.p, k, n);
    int lwork = 0;
    d.piv.reserve(k);
    CHECK(cusolverDnCgetrf_bufferSize(d.solver, k, k, s.den.p, k, &lwork));
    s.work.reserve(lwork);
    CHECK(cusolverDnCgetrf(d.solver, k, k, s.den.p, k, s.work.p, d.piv.p, d.info.p));
    d.check_info();
    CHECK(cusolverDnCgetrs(d.solver, CUBLAS_OP_N, k, n, s.den.p, k, d.piv.p, s.rhs.p, k, d.info.p));
    d.check_info();
    contract<<<(n * n + 255) / 256, 256>>>(s.rhs.p, s.vh.p, s.feedback.p, s.modes.p, k, n, n);
    s.gemm(n, n, n, s.t.p, s.vh.p, s.feedback.p, 1);
    accumulate<<<(n * n + 255) / 256, 256>>>(matrix.p, s.feedback.p, s.modes.p, n, s.invalid.p);
    CHECK(cudaGetLastError());
    int invalid;
    CHECK(cudaMemcpy(&invalid, s.invalid.p, sizeof(invalid), cudaMemcpyDeviceToHost));
    if (invalid)
        throw std::runtime_error("nonfinite CUDA layer");
    if (resident && !checkpoint)
        return false;
    d.download(t, matrix);
    return true;
}
#include "chart_cuda.inc"

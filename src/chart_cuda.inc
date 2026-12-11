// Real standing-wave chart of a lossless particle, kept on the device.
// Included at the end of dense_cuda.cu: it shares the handles, the buffers
// and the angular tables of the fast shell solver.
#include "chart_cuda.hpp"
namespace {
constexpr int chart_tile = 16;  // modes per tile edge in the assembly
constexpr int chart_chunk = 32; // polar nodes staged in shared memory
struct ChartPart {
    Buffer<float> regular, irregular;
    Buffer<int> pairs;
    size_t pair_count = 0;
    int n = 0, q = 0;
};
struct ChartStorage {
    ChartPart part[2];
    Buffer<ChartMode> modes;
    Buffer<float> weights, vt, field, x, vr, coupled, response, radial_field, radial_x, work, column;
    void release() {
        for (auto &p : part) {
            p.regular.release();
            p.irregular.release();
            p.pairs.release();
            p.n = p.q = 0;
            p.pair_count = 0;
        }
        for (auto *b : {&weights, &vt, &field, &x, &vr, &coupled, &response, &radial_field, &radial_x, &work, &column})
            b->release();
        modes.release();
    }
};
ChartStorage &chart_storage() {
    static ChartStorage storage;
    return storage;
}
// Tangential pair (u,v): (pi,tau) for magnetic and (tau,pi) for electric modes.
// Then u u' + v v' is the tangential product for equal and for mixed types.
__global__ void chart_assemble(const ChartMode *modes, int n, int q, int eigen, const double *pi,
                               const double *tau, const double *ang, const float *weight, int nt, int begin,
                               int end, double material, double inv_eps, float *vt, float *vr) {
    const int a = blockIdx.y, b = blockIdx.x;
    if (a > b)
        return;
    const int ty = threadIdx.y, tx = threadIdx.x;
    const int i = chart_tile * a + ty, j = chart_tile * b + tx;
    // One padding column: the inner loops read [tx][t] and [ty][t] for a fixed t, so without
    // it the 16 values of tx in a warp all hit the same shared-memory bank (16-way conflict).
    constexpr int pitch = chart_chunk + 1;
    __shared__ float ru[chart_tile][pitch], rv[chart_tile][pitch], rd[chart_tile][pitch];
    __shared__ float cu[chart_tile][pitch], cv[chart_tile][pitch], cd[chart_tile][pitch];
    __shared__ float mu[chart_tile][pitch], mv[chart_tile][pitch], md[chart_tile][pitch];
    const bool active = i < n && j < n && i <= j;
    int row_m = 0, col_m = 0, row_pol = 0, col_pol = 0;
    if (active) {
        row_m = modes[i].m;
        col_m = modes[j].m;
        row_pol = modes[i].pol;
        col_pol = modes[j].pol;
    }
    const bool mirror = eigen && active && row_m && col_m;
    const bool radial = active && row_pol && col_pol;
    const float *w0 = weight + size_t(abs(row_m - col_m) / 6) * nt;
    const float *w1 = weight + size_t(abs(row_m + col_m) / 6) * nt;
    const float sign = col_pol ? -eigen : eigen;
    double tang = 0., rad = 0.;
    for (int base = begin; base < end; base += chart_chunk) {
        const int count = min(chart_chunk, end - base);
        for (int e = ty * chart_tile + tx; e < chart_tile * chart_chunk; e += chart_tile * chart_tile) {
            const int mode = e / chart_chunk, node = e % chart_chunk;
            if (node >= count)
                continue;
            const int ri = chart_tile * a + mode, ci = chart_tile * b + mode;
            if (ri < n) {
                const ChartMode &v = modes[ri];
                const size_t p = size_t(v.index) * nt + base + node;
                const float pp = float(pi[p]), tt = float(tau[p]);
                ru[mode][node] = v.pol ? tt : pp;
                rv[mode][node] = v.pol ? pp : tt;
                rd[mode][node] = v.pol ? float(ang[p]) : 0.f;
            }
            if (ci < n) {
                const ChartMode &v = modes[ci];
                size_t p = size_t(v.index) * nt + base + node;
                float pp = float(pi[p]), tt = float(tau[p]);
                cu[mode][node] = v.pol ? tt : pp;
                cv[mode][node] = v.pol ? pp : tt;
                cd[mode][node] = v.pol ? float(ang[p]) : 0.f;
                if (eigen) {
                    p = size_t(v.mirror) * nt + base + node;
                    pp = float(pi[p]);
                    tt = float(tau[p]);
                    mu[mode][node] = v.pol ? tt : pp;
                    mv[mode][node] = v.pol ? pp : tt;
                    md[mode][node] = v.pol ? float(ang[p]) : 0.f;
                }
            }
        }
        __syncthreads();
        if (active) {
            float s0 = 0.f, r0 = 0.f, s1 = 0.f, r1 = 0.f;
            for (int t = 0; t < count; ++t) {
                const float w = w0[base + t];
                s0 += w * (ru[ty][t] * cu[tx][t] + rv[ty][t] * cv[tx][t]);
                r0 += w * rd[ty][t] * cd[tx][t];
            }
            if (mirror)
                for (int t = 0; t < count; ++t) {
                    const float w = w1[base + t];
                    s1 += w * (ru[ty][t] * mu[tx][t] + rv[ty][t] * mv[tx][t]);
                    r1 += w * rd[ty][t] * md[tx][t];
                }
            tang += double(s0) + double(sign) * s1;
            rad += double(r0) + double(sign) * r1;
        }
        __syncthreads();
    }
    if (!active)
        return;
    double factor = double(material) * modes[i].norm * modes[j].norm;
    if (eigen && ((row_m == 0) != (col_m == 0)))
        factor *= 1.4142135623730950488;
    const float value = float(factor * tang);
    vt[i + size_t(n) * j] = value;
    vt[j + size_t(n) * i] = value;
    if (radial) {
        const float r = float(factor * rad * modes[i].momentum * modes[j].momentum * inv_eps);
        vr[i + size_t(q) * j] = r;
        vr[j + size_t(q) * i] = r;
    }
}
// Modes with equal azimuthal index also couple through the complete circles,
// outside the node range of the partial arcs. One warp per pair reads the
// angular tables along the nodes, so the loads are coalesced.
__global__ void chart_same_m(const ChartMode *modes, int n, int q, const int *pairs, size_t count,
                             const double *pi, const double *tau, const double *ang, const float *weight,
                             int nt, int begin, int end, double material, double inv_eps, float *vt, float *vr) {
    const size_t id = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (id >= count)
        return;
    const int lane = threadIdx.x % 32;
    const int i = pairs[2 * id], j = pairs[2 * id + 1];
    const ChartMode row = modes[i], col = modes[j];
    const double *iu = (row.pol ? tau : pi) + size_t(row.index) * nt;
    const double *iv = (row.pol ? pi : tau) + size_t(row.index) * nt;
    const double *ju = (col.pol ? tau : pi) + size_t(col.index) * nt;
    const double *jv = (col.pol ? pi : tau) + size_t(col.index) * nt;
    const double *id_ = ang + size_t(row.index) * nt, *jd = ang + size_t(col.index) * nt;
    const bool radial = row.pol && col.pol;
    // FP32 products, FP64 sums: near-orthogonal pairs cancel over the nodes.
    double tang = 0., rad = 0.;
    for (int t = lane; t < nt; t += 32) {
        if (t >= begin && t < end)
            continue;
        const float w = weight[t];
        tang += double(w * (float(iu[t]) * float(ju[t]) + float(iv[t]) * float(jv[t])));
        if (radial)
            rad += double(w * float(id_[t]) * float(jd[t]));
    }
    for (int delta = 16; delta; delta /= 2) {
        tang += __shfl_down_sync(0xffffffffu, tang, delta);
        rad += __shfl_down_sync(0xffffffffu, rad, delta);
    }
    if (lane)
        return;
    const double factor = double(material) * row.norm * col.norm;
    const float value = float(factor * tang);
    vt[i + size_t(n) * j] += value;
    if (i != j)
        vt[j + size_t(n) * i] += value;
    if (radial) {
        const float r = float(factor * rad * row.momentum * col.momentum * inv_eps);
        vr[i + size_t(q) * j] += r;
        if (i != j)
            vr[j + size_t(q) * i] += r;
    }
}
// coupled = C Vt_ee C for the radial response (I + Vr C Vt_ee C)^-1 Vr.
__global__ void chart_coupled(const ChartMode *modes, const float *vt, int n, int q, float *out) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(q) * q)
        return;
    const int i = id % q, j = id / q;
    out[id] = modes[i].c * vt[i + size_t(n) * j] * modes[j].c;
}
__global__ void chart_add_identity(float *a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        a[i + size_t(n) * i] += 1.f;
}
__global__ void chart_field(const ChartMode *modes, const float *regular, const float *irregular, int n, int q,
                            float *field, float *radial) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * n)
        return;
    const int i = id % n, j = id / n;
    const ChartMode &v = modes[i];
    const float a = regular[id], b = irregular[id];
    field[id] = v.jt * a + v.yt * b;
    if (i < q)
        radial[i + size_t(q) * j] = v.jr * a + v.yr * b;
}
// radial(a,j) = (radial(a,j) - c_a x(a,j)) on the way in, c_a radial_x(a,j) on the way out.
__global__ void chart_radial_rhs(const ChartMode *modes, const float *x, int n, int q, float *radial) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(q) * n)
        return;
    const int a = id % q, j = id / q;
    radial[id] -= modes[a].c * x[a + size_t(n) * j];
}
__global__ void chart_radial_scale(const ChartMode *modes, const float *radial_x, int n, int q, float *out) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(q) * n)
        return;
    out[id] = modes[id % q].c * radial_x[id];
}
__global__ void chart_update(const ChartMode *modes, const float *x, const float *radial_x, int n, int q,
                             float *regular, float *irregular, int *invalid) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * n)
        return;
    const int i = id % n, j = id / n;
    const ChartMode &v = modes[i];
    float da = v.yt * x[id], db = v.jt * x[id];
    if (i < q) {
        const float r = radial_x[i + size_t(q) * j];
        da += v.yr * r;
        db += v.jr * r;
    }
    const float a = regular[id] + da, b = irregular[id] - db;
    regular[id] = a;
    irregular[id] = b;
    if (!isfinite(a) || !isfinite(b))
        atomicExch(invalid, 1);
}
__global__ void chart_rescale(const ChartMode *modes, int n, float *regular, float *irregular) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * n)
        return;
    const int shift = modes[id % n].shift;
    if (shift) {
        regular[id] = ldexpf(regular[id], shift);
        irregular[id] = ldexpf(irregular[id], -shift);
    }
}
// The Gram metric of the chart. The balanced metric counts the regular and the
// irregular coefficients alike, as FP32 stores them; the unitary metric weights
// the irregular part by 1/scale^2 and hides it for strongly evanescent modes.
__global__ void chart_weighted(const ChartMode *modes, const float *irregular, int n, bool balanced, float *out) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id < size_t(n) * n)
        out[id] = balanced ? irregular[id] : irregular[id] * modes[id % n].weight;
}
// Exact power-of-two column factors from the diagonal of the Gram matrix.
__global__ void chart_column_factors(const float *gram, int n, float *factor) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    const float d = gram[j + size_t(n) * j];
    factor[j] = d > 0.f && isfinite(d) ? ldexpf(1.f, -ilogbf(sqrtf(d))) : 1.f;
}
__global__ void chart_scale_gram(float *gram, const float *factor, int n) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id < size_t(n) * n)
        gram[id] *= factor[id % n] * factor[id / n];
}
__global__ void chart_scale_columns(float *regular, float *irregular, const float *factor, int n) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * n)
        return;
    const float f = factor[id / n];
    regular[id] *= f;
    irregular[id] *= f;
}
__global__ void chart_diagonal(const float *a, int n, float *out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n)
        out[j] = a[j + size_t(n) * j];
}
// M = A + i W with W = B/scale^2, and R = (-i B)^T for the transposed solve.
__global__ void chart_finish_input(const ChartMode *modes, const float *regular, const float *irregular, int n,
                                   cuFloatComplex *m, cuFloatComplex *r) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * n)
        return;
    const int i = id % n, j = id / n;
    const float b = irregular[id];
    m[id] = make_cuFloatComplex(regular[id], b * modes[i].weight);
    r[j + size_t(n) * i] = make_cuFloatComplex(0.f, -b);
}
// The same M in FP64 (from the FP32 chart), for the FP64 conversion.
__global__ void chart_finish_matrix64(const ChartMode *modes, const float *regular, const float *irregular, int n,
                                      cuDoubleComplex *m) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * n)
        return;
    m[id] = make_cuDoubleComplex(regular[id], double(irregular[id]) * modes[id % n].weight);
}
// Columns first .. first + count - 1 of R = (-i B)^T, for a chunk of the FP64 solve.
__global__ void chart_finish_rhs64(const float *irregular, int n, int first, int count, cuDoubleComplex *r) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * count)
        return;
    const int j = id % n, i = first + int(id / n);
    r[id] = make_cuDoubleComplex(0., -double(irregular[i + size_t(n) * j]));
}
__global__ void chart_round(const cuDoubleComplex *in, size_t count, cuFloatComplex *out) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id < count)
        out[id] = make_cuFloatComplex(float(in[id].x), float(in[id].y));
}
inline unsigned chart_blocks(size_t count) { return unsigned((count + 255) / 256); }
// Right-multiply the chart by the inverse Cholesky factor of its weighted Gram matrix.
double chart_orthonormalize(ChartStorage &s, ChartPart &p) {
    auto &d = device();
    const int n = p.n;
    const size_t nn = size_t(n) * n;
    const float one = 1.f, zero = 0.f;
    s.field.reserve(nn);
    s.x.reserve(nn);
    s.column.reserve(n);
    static const bool balanced = [] {
        const char *setting = std::getenv("IITM_CHART_METRIC");
        return !setting || std::string(setting) != "unitary";
    }();
    chart_weighted<<<chart_blocks(nn), 256>>>(s.modes.p, p.irregular.p, n, balanced, s.x.p);
    CHECK(cudaGetLastError());
    CHECK(cublasSsyrk(d.blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, n, n, &one, p.regular.p, n, &zero, s.field.p, n));
    CHECK(cublasSsyrk(d.blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, n, n, &one, s.x.p, n, &one, s.field.p, n));
    chart_column_factors<<<chart_blocks(n), 256>>>(s.field.p, n, s.column.p);
    chart_scale_gram<<<chart_blocks(nn), 256>>>(s.field.p, s.column.p, n);
    chart_scale_columns<<<chart_blocks(nn), 256>>>(p.regular.p, p.irregular.p, s.column.p, n);
    CHECK(cudaGetLastError());
    int lwork = 0;
    CHECK(cusolverDnSpotrf_bufferSize(d.solver, CUBLAS_FILL_MODE_UPPER, n, s.field.p, n, &lwork));
    s.work.reserve(lwork);
    CHECK(cusolverDnSpotrf(d.solver, CUBLAS_FILL_MODE_UPPER, n, s.field.p, n, s.work.p, lwork, d.info.p));
    int info = 0;
    CHECK(cudaMemcpy(&info, d.info.p, sizeof(info), cudaMemcpyDeviceToHost));
    if (info)
        throw std::runtime_error("chart Gram matrix is not positive definite; orthonormalize more often");
    chart_diagonal<<<chart_blocks(n), 256>>>(s.field.p, n, s.column.p);
    CHECK(cudaGetLastError());
    std::vector<float> diagonal(n);
    CHECK(cudaMemcpy(diagonal.data(), s.column.p, n * sizeof(float), cudaMemcpyDeviceToHost));
    float low = diagonal[0], high = diagonal[0];
    for (float v : diagonal) {
        low = std::min(low, v);
        high = std::max(high, v);
    }
    CHECK(cublasStrsm(d.blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, n,
                      &one, s.field.p, n, p.regular.p, n));
    CHECK(cublasStrsm(d.blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, n,
                      &one, s.field.p, n, p.irregular.p, n));
    return double(high) / low;
}
void chart_modes(ChartStorage &s, ChartPart &p, const std::vector<ChartMode> &modes) {
    if (int(modes.size()) != p.n)
        throw std::invalid_argument("chart mode count differs from the uploaded chart");
    upload_array(s.modes, modes);
    bool shifted = false;
    for (const auto &v : modes)
        shifted = shifted || v.shift;
    if (shifted) {
        chart_rescale<<<chart_blocks(size_t(p.n) * p.n), 256>>>(s.modes.p, p.n, p.regular.p, p.irregular.p);
        CHECK(cudaGetLastError());
    }
}
} // namespace
void cuda_chart_upload(int part, int n, int q, const std::vector<float> &regular,
                       const std::vector<float> &irregular, const std::vector<int> &same_m_pairs) {
    auto &p = chart_storage().part[part];
    const size_t nn = size_t(n) * n;
    if (regular.size() != nn || irregular.size() != nn || q > n)
        throw std::invalid_argument("chart upload dimensions");
    p.n = n;
    p.q = q;
    upload_array(p.regular, regular);
    upload_array(p.irregular, irregular);
    p.pair_count = same_m_pairs.size() / 2;
    if (p.pair_count)
        upload_array(p.pairs, same_m_pairs);
}
double cuda_chart_layer(int part, const std::vector<ChartMode> &modes, const ChartLayer &layer,
                        const std::vector<double> &fourier) {
    auto &s = chart_storage();
    auto &shell = shell_storage();
    auto &d = device();
    auto &p = s.part[part];
    const int n = p.n, q = p.q, nt = layer.nodes;
    const size_t nn = size_t(n) * n, qq = size_t(q) * q, qn = size_t(q) * n;
    const float one = 1.f, zero = 0.f;
    chart_modes(s, p, modes);
    double spread = 0.;
    if (layer.orthonormalize)
        spread = chart_orthonormalize(s, p);
    if (layer.new_weights) {
        std::vector<float> weights(fourier.begin(), fourier.end());
        upload_array(s.weights, weights);
    }
    s.vt.reserve(nn);
    s.field.reserve(nn);
    s.x.reserve(nn);
    s.vr.reserve(qq);
    s.coupled.reserve(qq);
    s.response.reserve(qq);
    s.radial_field.reserve(qn);
    s.radial_x.reserve(qn);
    const unsigned tiles = unsigned((n + chart_tile - 1) / chart_tile);
    chart_assemble<<<dim3(tiles, tiles), dim3(chart_tile, chart_tile)>>>(
        s.modes.p, n, q, layer.eigen, shell.pi.p, shell.tau.p, shell.angular.p, s.weights.p, nt, layer.begin,
        layer.end, layer.material, layer.inv_eps, s.vt.p, s.vr.p);
    CHECK(cudaGetLastError());
    if (p.pair_count && (layer.begin > 0 || layer.end < nt)) {
        chart_same_m<<<chart_blocks(32 * p.pair_count), 256>>>(
            s.modes.p, n, q, p.pairs.p, p.pair_count, shell.pi.p, shell.tau.p, shell.angular.p, s.weights.p, nt,
            layer.begin, layer.end, layer.material, layer.inv_eps, s.vt.p, s.vr.p);
        CHECK(cudaGetLastError());
    }
    if (q) {
        // response = (I + Vr C Vt_ee C)^-1 Vr, formed once for all incident columns.
        chart_coupled<<<chart_blocks(qq), 256>>>(s.modes.p, s.vt.p, n, q, s.coupled.p);
        CHECK(cudaGetLastError());
        CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, q, q, q, &one, s.vr.p, q, s.coupled.p, q, &zero,
                          s.response.p, q));
        chart_add_identity<<<chart_blocks(q), 256>>>(s.response.p, q);
        CHECK(cudaGetLastError());
        int lwork = 0;
        CHECK(cusolverDnSgetrf_bufferSize(d.solver, q, q, s.response.p, q, &lwork));
        s.work.reserve(lwork);
        d.piv.reserve(q);
        CHECK(cusolverDnSgetrf(d.solver, q, q, s.response.p, q, s.work.p, d.piv.p, d.info.p));
        d.check_info();
        CHECK(cusolverDnSgetrs(d.solver, CUBLAS_OP_N, q, q, s.response.p, q, d.piv.p, s.vr.p, q, d.info.p));
        d.check_info();
    }
    chart_field<<<chart_blocks(nn), 256>>>(s.modes.p, p.regular.p, p.irregular.p, n, q, s.field.p,
                                           s.radial_field.p);
    CHECK(cudaGetLastError());
    CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, s.vt.p, n, s.field.p, n, &zero, s.x.p, n));
    if (q) {
        chart_radial_rhs<<<chart_blocks(qn), 256>>>(s.modes.p, s.x.p, n, q, s.radial_field.p);
        CHECK(cudaGetLastError());
        CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, q, n, q, &one, s.vr.p, q, s.radial_field.p, q, &zero,
                          s.radial_x.p, q));
        chart_radial_scale<<<chart_blocks(qn), 256>>>(s.modes.p, s.radial_x.p, n, q, s.radial_field.p);
        CHECK(cudaGetLastError());
        // The electric modes are the first q columns of Vt.
        CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, q, &one, s.vt.p, n, s.radial_field.p, q, &one,
                          s.x.p, n));
    }
    shell.invalid.reserve(1);
    CHECK(cudaMemset(shell.invalid.p, 0, sizeof(int)));
    chart_update<<<chart_blocks(nn), 256>>>(s.modes.p, s.x.p, s.radial_x.p, n, q, p.regular.p, p.irregular.p,
                                            shell.invalid.p);
    CHECK(cudaGetLastError());
    int invalid = 0;
    CHECK(cudaMemcpy(&invalid, shell.invalid.p, sizeof(invalid), cudaMemcpyDeviceToHost));
    if (invalid)
        throw std::runtime_error("nonfinite CUDA chart layer");
    return spread;
}
double cuda_chart_download(int part, const std::vector<ChartMode> &modes, std::vector<float> &regular,
                           std::vector<float> &irregular) {
    auto &s = chart_storage();
    auto &p = s.part[part];
    const size_t nn = size_t(p.n) * p.n;
    chart_modes(s, p, modes);
    const double spread = chart_orthonormalize(s, p);
    regular.resize(nn);
    irregular.resize(nn);
    CHECK(cudaMemcpy(regular.data(), p.regular.p, nn * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(irregular.data(), p.irregular.p, nn * sizeof(float), cudaMemcpyDeviceToHost));
    return spread;
}
double cuda_chart_matrix(int part, const std::vector<ChartMode> &modes, std::vector<float> &y, bool fp64) {
    auto &s = chart_storage();
    auto &d = device();
    auto &p = s.part[part];
    const int n = p.n;
    const size_t nn = size_t(n) * n;
    chart_modes(s, p, modes);
    const double spread = chart_orthonormalize(s, p);
    // Free the layer buffers: the two complex matrices need their room.
    for (auto *b : {&s.vt, &s.field, &s.x, &s.vr, &s.coupled, &s.response, &s.radial_field, &s.radial_x})
        b->release();
    y.resize(2 * nn);
    if (fp64) {
        // FP64 LU of M, then the right-hand sides in column chunks of about 512 MB, so the
        // peak (M in FP64, one chunk, the chart) stays below that of the layers.
        Buffer<cuDoubleComplex> m, r, work;
        Buffer<cuFloatComplex> rounded;
        m.reserve(nn);
        chart_finish_matrix64<<<chart_blocks(nn), 256>>>(s.modes.p, p.regular.p, p.irregular.p, n, m.p);
        CHECK(cudaGetLastError());
        int lwork = 0;
        CHECK(cusolverDnZgetrf_bufferSize(d.solver, n, n, m.p, n, &lwork));
        work.reserve(lwork);
        d.piv.reserve(n);
        CHECK(cusolverDnZgetrf(d.solver, n, n, m.p, n, work.p, d.piv.p, d.info.p));
        d.check_info();
        work.release();
        const int chunk = int(std::max<size_t>(1, std::min<size_t>(n, (size_t(512) << 20) / (16 * size_t(n)))));
        r.reserve(size_t(n) * chunk);
        rounded.reserve(size_t(n) * chunk);
        for (int first = 0; first < n; first += chunk) {
            const int count = std::min(chunk, n - first);
            const size_t size = size_t(n) * count;
            chart_finish_rhs64<<<chart_blocks(size), 256>>>(p.irregular.p, n, first, count, r.p);
            CHECK(cudaGetLastError());
            // Y M = -i B  <=>  M^T Y^T = (-i B)^T, column by column of (-i B)^T.
            CHECK(cusolverDnZgetrs(d.solver, CUBLAS_OP_T, n, count, m.p, n, d.piv.p, r.p, n, d.info.p));
            d.check_info();
            chart_round<<<chart_blocks(size), 256>>>(r.p, size, rounded.p);
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpy(y.data() + 2 * size_t(n) * first, rounded.p, size * sizeof(cuFloatComplex),
                             cudaMemcpyDeviceToHost));
        }
        return spread;
    }
    Buffer<cuFloatComplex> m, r;
    m.reserve(nn);
    r.reserve(nn);
    chart_finish_input<<<chart_blocks(nn), 256>>>(s.modes.p, p.regular.p, p.irregular.p, n, m.p, r.p);
    CHECK(cudaGetLastError());
    int lwork = 0;
    CHECK(cusolverDnCgetrf_bufferSize(d.solver, n, n, m.p, n, &lwork));
    Buffer<cuFloatComplex> work;
    work.reserve(lwork);
    d.piv.reserve(n);
    CHECK(cusolverDnCgetrf(d.solver, n, n, m.p, n, work.p, d.piv.p, d.info.p));
    d.check_info();
    work.release();
    // Y M = -i B  <=>  M^T Y^T = (-i B)^T.
    CHECK(cusolverDnCgetrs(d.solver, CUBLAS_OP_T, n, n, m.p, n, d.piv.p, r.p, n, d.info.p));
    d.check_info();
    CHECK(cudaMemcpy(y.data(), r.p, nn * sizeof(cuFloatComplex), cudaMemcpyDeviceToHost));
    return spread;
}
void cuda_chart_release() { chart_storage().release(); }

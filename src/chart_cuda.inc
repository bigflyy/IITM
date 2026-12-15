// Real standing-wave chart of a lossless particle, kept on the device.
// Included at the end of dense_cuda.cu: it shares the handles, the buffers
// and the angular tables of the fast shell solver.
#include "chart_cuda.hpp"
#include <chrono>
#include <cstdio>
#include <map>
namespace {
// IITM_CHART_TIMING=1: synchronize after every section of a chart layer and print the section times
// (milliseconds) once per layer. A diagnostic: the synchronizations cost a little time themselves.
struct ChartTimer {
    bool on = std::getenv("IITM_CHART_TIMING") != nullptr;
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    std::map<std::string, double> sections;
    void mark(const char *name) {
        if (!on)
            return;
        cudaDeviceSynchronize();
        const auto now = std::chrono::steady_clock::now();
        sections[name] += std::chrono::duration<double, std::milli>(now - last).count();
        last = now;
    }
    void print(int part) {
        if (!on)
            return;
        std::string line = "chart timing part " + std::to_string(part) + ":";
        for (const auto &entry : sections)
            line += " " + entry.first + " " + std::to_string(int(entry.second + .5));
        std::fprintf(stderr, "%s\n", line.c_str());
        sections.clear();
    }
};
ChartTimer &chart_timer() {
    static ChartTimer timer;
    return timer;
}
constexpr int chart_tile = 16;  // modes per tile edge in the assembly
constexpr int chart_chunk = 32; // polar nodes staged in shared memory
// Modes of one chart grouped by azimuthal index m, for the factored material operator.
// Inside a group the device rows keep their order, so its electric modes come first.
struct ChartGroups {
    bool ready = false;
    std::vector<int> m;          // azimuthal index of every group, ascending
    std::vector<int> offset;     // first grouped row of every group, and the row count at the end
    std::vector<int> electric;   // electric modes of every group
    std::vector<int> block;      // start of every group's complete-circle block, and the total at the end
    size_t pair_count = 0, electric_pairs = 0;
    Buffer<int> perm;            // grouped row -> device row
    Buffer<int> rank;            // device row -> grouped row
    Buffer<int> group_m;         // m of every group, on the device
    Buffer<int> quads;           // equal-m pairs: device rows i <= j, block positions (i,j) and (j,i)
    Buffer<int> ee_pairs;        // equal-m pairs of two electric modes (device rows < q)
    void release() {
        for (auto *b : {&perm, &rank, &group_m, &quads, &ee_pairs})
            b->release();
        ready = false;
    }
};
struct ChartPart {
    Buffer<float> regular, irregular;
    Buffer<int> pairs;
    size_t pair_count = 0;
    int n = 0, q = 0;
    ChartGroups groups;
};
struct ChartStorage {
    ChartPart part[2];
    Buffer<ChartMode> modes;
    Buffer<float> weights, vt, field, x, vr, coupled, response, radial_field, radial_x, work, column;
    // Factored material operator: q x q blocks, node tables, mixing matrices, complete-circle blocks
    // and the buffers of one column chunk.
    // The grouped input of a chunk lives in s.field and its result in s.x (both n x n, kept for the
    // re-orthonormalization); xc only in the compare mode, where s.x holds the dense reference.
    Buffer<float> vee, vrf, table, mix, blocks, grouped_x, xc, rf, rx, y, z;
    Buffer<double> check;
    void release_factored() {
        for (auto *b : {&vee, &vrf, &table, &mix, &blocks, &grouped_x, &xc, &rf, &rx, &y, &z})
            b->release();
        check.release();
    }
    void release() {
        for (auto &p : part) {
            p.regular.release();
            p.irregular.release();
            p.pairs.release();
            p.groups.release();
            p.n = p.q = 0;
            p.pair_count = 0;
        }
        for (auto *b : {&weights, &vt, &field, &x, &vr, &coupled, &response, &radial_field, &radial_x, &work, &column})
            b->release();
        release_factored();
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

// ---- Factored material operator (IITM_CHART_MATERIAL) ----
// The tangential material matrix over the partial-arc nodes t in [begin, end) is
//   Vt(i,j) = material p(m_i,m_j) norm_i norm_j sum_t [ f_|m_i-m_j|/6(t) (u_i u_j + v_i v_j)(t)
//             + phase_j f_(m_i+m_j)/6(t) (u_i u~_j + v_i v~_j)(t) ],
// with the mirror tables u~ = s_u u and v~ = s_v v of the mode -m_j. The tables give
// pi_{l,-m} = -(-1)^m pi_{l,m}, tau_{l,-m} = (-1)^m tau_{l,m}; with the column phase eigen (magnetic)
// or -eigen (electric) both wave types get phase s_u = -eigen (-1)^m, phase s_v = eigen (-1)^m.
// So Vt G = sum over c in (u, v) of U_c . (W_c * (U_c^T G)): a GEMM from every m group to the nodes,
// node by node an M x M mix of the groups with W_c(t)[m,m'] = material p(m,m') (f_|m-m'|/6(t)
// + s_c(m') f_(m+m')/6(t)), and a GEMM back. The complete circles couple equal m only: one dense
// block per group. About 8 nt_p n^2 flops instead of 2 n^3.

// Kernel: the table U(g, t') = norm u(t') for t' < nodes and norm v(t' - nodes) after, rows in grouped
// order: both components side by side, so one GEMM serves both.
__global__ void chart_factor_tables(const ChartMode *modes, const int *perm, int n, int nodes, int begin, int nt,
                                    const double *pi, const double *tau, float *table) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * nodes)
        return;
    const int g = int(id % n), t = int(id / n);
    const ChartMode mode = modes[perm[g]];
    const size_t p = size_t(mode.index) * nt + begin + t;
    const double a = pi[p], b = tau[p];
    table[id] = float(mode.norm * (mode.pol ? b : a));
    table[id + size_t(n) * nodes] = float(mode.norm * (mode.pol ? a : b));
}
// Kernel: the node-wise mixing matrices, stored transposed for Z_t = Y_t W_t^T: entry (b, a) of node t
// holds W(t)[m_a, m_b]; the v component's matrices follow the u component's (w1 = w0 + groups^2 nodes).
__global__ void chart_factor_mix(const int *group_m, int groups, int nodes, int begin, int nt, const float *weight,
                                 int eigen, double material, float *w0) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(groups) * groups * nodes)
        return;
    const int a = int(id % groups), b = int((id / groups) % groups), t = int(id / (size_t(groups) * groups));
    const int ma = group_m[a], mb = group_m[b];
    const double direct = weight[size_t(abs(ma - mb) / 6) * nt + begin + t];
    const double mirror = eigen && ma && mb ? double(weight[size_t(abs(ma + mb) / 6) * nt + begin + t]) : 0.;
    const double pair = eigen && ((ma == 0) != (mb == 0)) ? 1.4142135623730950488 : 1.;
    const double phase = double(eigen) * ((mb & 1) ? -1. : 1.);
    const size_t out = size_t(b) + size_t(groups) * a + size_t(groups) * groups * t;
    w0[out] = float(material * pair * (direct - phase * mirror));
    w0[out + size_t(groups) * groups * nodes] = float(material * pair * (direct + phase * mirror));
}
// Kernel: the complete-circle part of equal-m pairs into one dense block per m group (chart_same_m's sum).
__global__ void chart_same_m_blocks(const ChartMode *modes, const int *quads, size_t count, const double *pi,
                                    const double *tau, const float *weight, int nt, int begin, int end,
                                    double material, float *blocks) {
    const size_t id = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (id >= count)
        return;
    const int lane = threadIdx.x % 32;
    const int i = quads[4 * id], j = quads[4 * id + 1];
    const ChartMode row = modes[i], col = modes[j];
    const double *iu = (row.pol ? tau : pi) + size_t(row.index) * nt;
    const double *iv = (row.pol ? pi : tau) + size_t(row.index) * nt;
    const double *ju = (col.pol ? tau : pi) + size_t(col.index) * nt;
    const double *jv = (col.pol ? pi : tau) + size_t(col.index) * nt;
    double tang = 0.;
    for (int t = lane; t < nt; t += 32) {
        if (t >= begin && t < end)
            continue;
        const float w = weight[t];
        tang += double(w * (float(iu[t]) * float(ju[t]) + float(iv[t]) * float(jv[t])));
    }
    for (int delta = 16; delta; delta /= 2)
        tang += __shfl_down_sync(0xffffffffu, tang, delta);
    if (lane)
        return;
    const float value = float(double(material) * row.norm * col.norm * tang);
    blocks[quads[4 * id + 2]] = value;
    blocks[quads[4 * id + 3]] = value;
}
// Kernel: one column chunk of the field (jt A + yt B) in grouped row order, and its radial part (jr A + yr B)
// of the electric modes in device order. Threads follow the device rows, so the reads are coalesced.
__global__ void chart_factor_gather(const ChartMode *modes, const int *rank, const float *regular,
                                    const float *irregular, int n, int q, int first, int cols, float *grouped,
                                    float *radial) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * cols)
        return;
    const int d = int(id % n), j = int(id / n);
    const ChartMode &v = modes[d];
    const size_t source = size_t(d) + size_t(n) * (first + j);
    const float a = regular[source], b = irregular[source];
    grouped[rank[d] + size_t(n) * j] = v.jt * a + v.yt * b;
    if (d < q)
        radial[d + size_t(q) * j] = v.jr * a + v.yr * b;
}
// Kernel: grouped rows back to device rows, written or added.
__global__ void chart_factor_scatter(const int *perm, const float *grouped, int n, int cols, bool add, float *x) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * cols)
        return;
    const size_t out = size_t(perm[id % n]) + size_t(n) * (id / n);
    x[out] = add ? x[out] + grouped[id] : grouped[id];
}
// Kernel: radial(a,j) -= c_a x(a,j) for one chunk (chart_radial_rhs).
__global__ void chart_factor_radial_rhs(const ChartMode *modes, const float *x, int n, int q, int cols,
                                        float *radial) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(q) * cols)
        return;
    const int a = int(id % q), j = int(id / q);
    radial[id] -= modes[a].c * x[a + size_t(n) * j];
}
// Kernel: c_a radial_x(a,j) into the electric rows of the grouped input (chart_radial_scale).
__global__ void chart_factor_radial_in(const ChartMode *modes, const int *rank, const float *radial_x, int n, int q,
                                       int cols, float *grouped) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(q) * cols)
        return;
    const int a = int(id % q), j = int(id / q);
    grouped[rank[a] + size_t(n) * j] = modes[a].c * radial_x[id];
}
// Kernel: chart_update for the columns first .. first + cols - 1.
__global__ void chart_update_columns(const ChartMode *modes, const float *x, const float *radial_x, int n, int q,
                                     int first, int cols, float *regular, float *irregular, int *invalid) {
    const size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= size_t(n) * cols)
        return;
    const int i = int(id % n), j = int(id / n);
    const ChartMode &v = modes[i];
    float da = v.yt * x[id], db = v.jt * x[id];
    if (i < q) {
        const float r = radial_x[i + size_t(q) * j];
        da += v.yr * r;
        db += v.jr * r;
    }
    const size_t at = size_t(i) + size_t(n) * (first + j);
    const float a = regular[at] + da, b = irregular[at] - db;
    regular[at] = a;
    irregular[at] = b;
    if (!isfinite(a) || !isfinite(b))
        atomicExch(invalid, 1);
}
// Kernel: sum of (a - ref)^2 and of ref^2, for the compare mode.
__global__ void chart_factor_difference(const float *a, const float *ref, size_t count, double *sums) {
    __shared__ double diff[256], norm[256];
    double d = 0., r = 0.;
    for (size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x; id < count; id += size_t(gridDim.x) * blockDim.x) {
        const double e = double(a[id]) - double(ref[id]);
        d += e * e;
        r += double(ref[id]) * double(ref[id]);
    }
    diff[threadIdx.x] = d;
    norm[threadIdx.x] = r;
    __syncthreads();
    for (int s = blockDim.x / 2; s; s /= 2) {
        if (threadIdx.x < s) {
            diff[threadIdx.x] += diff[threadIdx.x + s];
            norm[threadIdx.x] += norm[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (!threadIdx.x) {
        atomicAdd(sums, diff[0]);
        atomicAdd(sums + 1, norm[0]);
    }
}
// Buffers sized by the node count, which grows layer by layer outward: grow them by half again at
// once, so a march does not free and allocate them (both synchronize the device) in most layers.
template <class T> void reserve_ahead(Buffer<T> &b, size_t count) {
    if (count > b.cap)
        b.reserve(std::max(count, b.cap + b.cap / 2));
}
enum class ChartMaterial { dense, factored, always, compare };
// IITM_CHART_MATERIAL: factored (default: per layer, when its flops are lower), dense, factored-always,
// or compare (the dense layer, plus the factored product of the same layer measured against it).
// factored is the default since plan 02 stage C3 (2026-12-15): a full ka = 200 block on the RTX 3090 Ti took
// 27.9 min against 46.8 with dense, and the whole L = 200 block on the RTX 4070 was closer to FP64 (7.1e-6
// against 9.6e-6).
ChartMaterial chart_material() {
    static const ChartMaterial value = [] {
        const char *setting = std::getenv("IITM_CHART_MATERIAL");
        const std::string s = setting ? setting : "factored";
        if (s == "dense")
            return ChartMaterial::dense;
        if (s == "factored")
            return ChartMaterial::factored;
        if (s == "factored-always")
            return ChartMaterial::always;
        if (s == "compare")
            return ChartMaterial::compare;
        throw std::invalid_argument("IITM_CHART_MATERIAL must be dense, factored, factored-always or compare");
    }();
    return value;
}
// Groups the device rows of a chart by m, once per uploaded chart.
void chart_groups(ChartPart &p, const std::vector<ChartMode> &modes) {
    auto &g = p.groups;
    if (g.ready)
        return;
    std::map<int, std::vector<int>> by_m;
    for (int d = 0; d < p.n; ++d) {
        if ((d < p.q) != (modes[d].pol == 1))
            throw std::logic_error("chart rows: electric modes must come first");
        by_m[modes[d].m].push_back(d);
    }
    g.m.clear();
    g.electric.clear();
    g.offset.assign(1, 0);
    g.block.assign(1, 0);
    std::vector<int> perm, rank(p.n), quads, ee;
    for (const auto &entry : by_m) {
        const auto &rows = entry.second;
        const int l = int(rows.size()), base = g.offset.back(), block = g.block.back();
        int electric = 0;
        for (int x = 0; x < l; ++x) {
            rank[rows[x]] = base + x;
            perm.push_back(rows[x]);
            electric += rows[x] < p.q;
            for (int y = x; y < l; ++y) {
                quads.insert(quads.end(), {rows[x], rows[y], block + x + l * y, block + y + l * x});
                if (rows[y] < p.q)
                    ee.insert(ee.end(), {rows[x], rows[y]});
            }
        }
        g.m.push_back(entry.first);
        g.electric.push_back(electric);
        g.offset.push_back(base + l);
        g.block.push_back(block + l * l);
    }
    g.pair_count = quads.size() / 4;
    g.electric_pairs = ee.size() / 2;
    upload_array(g.perm, perm);
    upload_array(g.rank, rank);
    upload_array(g.group_m, g.m);
    upload_array(g.quads, quads);
    if (!ee.empty())
        upload_array(g.ee_pairs, ee);
    g.ready = true;
}
// Whether this layer takes the factored product: its flops (both products, the radial one reads only
// the electric rows) against the dense 2 n^2 (n + q), with a margin for its smaller GEMMs.
bool chart_use_factored(const ChartPart &p, int nodes) {
    const auto mode = chart_material();
    if (mode == ChartMaterial::dense)
        return false;
    if (mode != ChartMaterial::factored)
        return true;
    static const double ratio = std::getenv("IITM_CHART_FACTORED_RATIO")
                                    ? std::stod(std::getenv("IITM_CHART_FACTORED_RATIO"))
                                    : .5;
    const double n = p.n, q = p.q, groups = double(p.groups.m.size());
    const double mixed = 2. * groups * groups * nodes;
    const double factored = 2. * n * ((2. * nodes * n + mixed + 2. * nodes * n) + (2. * nodes * q + mixed + 2. * nodes * n));
    const double blocks = 2. * double(p.groups.block.back()) * (n + q);
    return factored + blocks < ratio * 2. * n * n * (n + q);
}
// X = Vt G for one chunk of cols columns, in grouped row order (s.grouped_x). G is grouped (n x cols); with
// electric_only only its electric rows are read (the radial correction of the layer).
void chart_factored_apply(ChartStorage &s, ChartPart &p, const float *grouped, int cols, int nodes,
                          bool electric_only, bool same_m) {
    auto &d = device();
    const auto &g = p.groups;
    const int n = p.n, groups = int(g.m.size());
    const float one = 1.f, zero = 0.f;
    auto &timer = chart_timer();
    timer.mark("f_apply_enter");
    CHECK(cudaMemset(s.grouped_x.p, 0, size_t(n) * cols * sizeof(float)));
    if (nodes) {
        const int both = 2 * nodes; // the u nodes, then the v nodes
        if (electric_only)
            CHECK(cudaMemset(s.y.p, 0, size_t(cols) * groups * both * sizeof(float)));
        // Y(col, group, t') = sum over the group's rows of G(row, col) U(row, t').
        for (int k = 0; k < groups; ++k) {
            const int rows = electric_only ? g.electric[k] : g.offset[k + 1] - g.offset[k];
            if (rows)
                CHECK(cublasSgemm(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, cols, both, rows, &one, grouped + g.offset[k], n,
                                  s.table.p + g.offset[k], n, &zero, s.y.p + size_t(cols) * k, cols * groups));
        }
        timer.mark("p_to_nodes");
        // Node by node (u nodes with W_u, v nodes with W_v): Z_t' (cols x groups) = Y_t' W_t'^T.
        CHECK(cublasSgemmStridedBatched(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, cols, groups, groups, &one, s.y.p, cols,
                                        (long long)cols * groups, s.mix.p, groups, (long long)groups * groups, &zero,
                                        s.z.p, cols, (long long)cols * groups, both));
        timer.mark("p_mix");
        // X(group rows, col) = U(group rows, t') Z(col, group, t')^T, summed over both components.
        for (int k = 0; k < groups; ++k) {
            const int rows = g.offset[k + 1] - g.offset[k];
            CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_T, rows, cols, both, &one, s.table.p + g.offset[k], n,
                              s.z.p + size_t(cols) * k, cols * groups, &one, s.grouped_x.p + g.offset[k], n));
        }
        timer.mark("p_back");
    }
    if (same_m)
        for (int k = 0; k < groups; ++k) {
            const int rows = g.offset[k + 1] - g.offset[k], inner = electric_only ? g.electric[k] : rows;
            if (inner)
                CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, inner, &one, s.blocks.p + g.block[k],
                                  rows, grouped + g.offset[k], n, &one, s.grouped_x.p + g.offset[k], n));
        }
    timer.mark("p_blocks");
}
// One chart layer with the factored material operator, column chunk by column chunk. With update the
// chart advances; with compare the chunk results are measured against the dense layer's s.x and
// s.radial_x (relative Frobenius differences returned in compare[0], compare[1]).
void chart_factored_layer(ChartStorage &s, ChartPart &p, const ChartLayer &layer, bool update, double *compare) {
    auto &d = device();
    auto &shell = shell_storage();
    const auto &g = p.groups;
    const int n = p.n, q = p.q, nt = layer.nodes, nodes = layer.end - layer.begin, groups = int(g.m.size());
    const size_t qq = size_t(q) * q;
    const float one = 1.f, zero = 0.f;
    const bool circles = layer.begin > 0 || layer.end < nt;
    if (q) {
        // Vt_ee and Vr: the electric modes are the first q device rows.
        s.vee.reserve(qq);
        s.vrf.reserve(qq);
        s.coupled.reserve(qq);
        s.response.reserve(qq);
        const unsigned tiles = unsigned((q + chart_tile - 1) / chart_tile);
        chart_assemble<<<dim3(tiles, tiles), dim3(chart_tile, chart_tile)>>>(
            s.modes.p, q, q, layer.eigen, shell.pi.p, shell.tau.p, shell.angular.p, s.weights.p, nt, layer.begin,
            layer.end, layer.material, layer.inv_eps, s.vee.p, s.vrf.p);
        CHECK(cudaGetLastError());
        if (g.electric_pairs && circles) {
            chart_same_m<<<chart_blocks(32 * g.electric_pairs), 256>>>(
                s.modes.p, q, q, g.ee_pairs.p, g.electric_pairs, shell.pi.p, shell.tau.p, shell.angular.p,
                s.weights.p, nt, layer.begin, layer.end, layer.material, layer.inv_eps, s.vee.p, s.vrf.p);
            CHECK(cudaGetLastError());
        }
        chart_coupled<<<chart_blocks(qq), 256>>>(s.modes.p, s.vee.p, q, q, s.coupled.p);
        CHECK(cudaGetLastError());
        CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, q, q, q, &one, s.vrf.p, q, s.coupled.p, q, &zero,
                          s.response.p, q));
        chart_add_identity<<<chart_blocks(q), 256>>>(s.response.p, q);
        CHECK(cudaGetLastError());
        int lwork = 0;
        CHECK(cusolverDnSgetrf_bufferSize(d.solver, q, q, s.response.p, q, &lwork));
        s.work.reserve(lwork);
        d.piv.reserve(q);
        CHECK(cusolverDnSgetrf(d.solver, q, q, s.response.p, q, s.work.p, d.piv.p, d.info.p));
        d.check_info();
        CHECK(cusolverDnSgetrs(d.solver, CUBLAS_OP_N, q, q, s.response.p, q, d.piv.p, s.vrf.p, q, d.info.p));
        d.check_info();
    }
    auto &timer = chart_timer();
    timer.mark("f_qq_response");
    if (nodes) {
        reserve_ahead(s.table, size_t(n) * 2 * nodes);
        reserve_ahead(s.mix, size_t(groups) * groups * 2 * nodes);
        chart_factor_tables<<<chart_blocks(size_t(n) * nodes), 256>>>(s.modes.p, g.perm.p, n, nodes, layer.begin, nt,
                                                                      shell.pi.p, shell.tau.p, s.table.p);
        chart_factor_mix<<<chart_blocks(size_t(groups) * groups * nodes), 256>>>(
            g.group_m.p, groups, nodes, layer.begin, nt, s.weights.p, layer.eigen, layer.material, s.mix.p);
        CHECK(cudaGetLastError());
    }
    const bool same_m = g.pair_count && circles;
    if (same_m) {
        s.blocks.reserve(g.block.back());
        chart_same_m_blocks<<<chart_blocks(32 * g.pair_count), 256>>>(s.modes.p, g.quads.p, g.pair_count, shell.pi.p,
                                                                      shell.tau.p, s.weights.p, nt, layer.begin,
                                                                      layer.end, layer.material, s.blocks.p);
        CHECK(cudaGetLastError());
    }
    timer.mark("f_tables");
    // Column chunk: Y and Z take cols x groups x 2 nodes floats each, at most IITM_CHART_CHUNK_MB (1024)
    // together. The grouped input uses s.field and the result s.x: the re-orthonormalization keeps both.
    static const double budget = (std::getenv("IITM_CHART_CHUNK_MB") ? std::stod(std::getenv("IITM_CHART_CHUNK_MB"))
                                                                     : 1024.) * 1048576.;
    const double per_column = 16. * groups * std::max(nodes, 1);
    int chunk = int(std::min<double>(n, budget / per_column));
    chunk = std::min(n, std::max(64, chunk / 64 * 64));
    const size_t nn = size_t(n) * n;
    s.field.reserve(nn);
    s.x.reserve(nn);
    s.grouped_x.reserve(size_t(n) * chunk);
    if (compare)
        s.xc.reserve(size_t(n) * chunk);
    s.rf.reserve(size_t(std::max(q, 1)) * chunk);
    s.rx.reserve(size_t(std::max(q, 1)) * chunk);
    reserve_ahead(s.y, size_t(chunk) * groups * 2 * std::max(nodes, 1));
    reserve_ahead(s.z, size_t(chunk) * groups * 2 * std::max(nodes, 1));
    timer.mark("f_reserve");
    if (compare) {
        s.check.reserve(4);
        CHECK(cudaMemset(s.check.p, 0, 4 * sizeof(double)));
    }
    shell.invalid.reserve(1);
    CHECK(cudaMemset(shell.invalid.p, 0, sizeof(int)));
    for (int first = 0; first < n; first += chunk) {
        const int cols = std::min(chunk, n - first);
        const size_t size = size_t(n) * cols, radial = size_t(q) * cols;
        float *grouped = s.field.p, *xc = compare ? s.xc.p : s.x.p + size_t(n) * first;
        chart_factor_gather<<<chart_blocks(size), 256>>>(s.modes.p, g.rank.p, p.regular.p, p.irregular.p, n, q, first,
                                                         cols, grouped, s.rf.p);
        CHECK(cudaGetLastError());
        timer.mark("f_gather");
        chart_factored_apply(s, p, grouped, cols, nodes, false, same_m);
        timer.mark("f_apply_full");
        chart_factor_scatter<<<chart_blocks(size), 256>>>(g.perm.p, s.grouped_x.p, n, cols, false, xc);
        CHECK(cudaGetLastError());
        if (q) {
            chart_factor_radial_rhs<<<chart_blocks(radial), 256>>>(s.modes.p, xc, n, q, cols, s.rf.p);
            CHECK(cudaGetLastError());
            CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, q, cols, q, &one, s.vrf.p, q, s.rf.p, q, &zero, s.rx.p,
                              q));
            chart_factor_radial_in<<<chart_blocks(radial), 256>>>(s.modes.p, g.rank.p, s.rx.p, n, q, cols,
                                                                  grouped);
            CHECK(cudaGetLastError());
            timer.mark("f_radial");
            chart_factored_apply(s, p, grouped, cols, nodes, true, same_m);
            timer.mark("f_apply_electric");
            chart_factor_scatter<<<chart_blocks(size), 256>>>(g.perm.p, s.grouped_x.p, n, cols, true, xc);
            CHECK(cudaGetLastError());
        }
        if (compare) {
            chart_factor_difference<<<256, 256>>>(xc, s.x.p + size_t(n) * first, size, s.check.p);
            if (q)
                chart_factor_difference<<<256, 256>>>(s.rx.p, s.radial_x.p + size_t(q) * first, radial, s.check.p + 2);
            CHECK(cudaGetLastError());
        }
        if (update) {
            chart_update_columns<<<chart_blocks(size), 256>>>(s.modes.p, xc, s.rx.p, n, q, first, cols,
                                                              p.regular.p, p.irregular.p, shell.invalid.p);
            CHECK(cudaGetLastError());
        }
        timer.mark("f_update");
    }
    if (compare) {
        double sums[4];
        CHECK(cudaMemcpy(sums, s.check.p, sizeof(sums), cudaMemcpyDeviceToHost));
        compare[0] = sums[1] > 0. ? std::sqrt(sums[0] / sums[1]) : 0.;
        compare[1] = sums[3] > 0. ? std::sqrt(sums[2] / sums[3]) : 0.;
    }
    if (update) {
        int invalid = 0;
        CHECK(cudaMemcpy(&invalid, shell.invalid.p, sizeof(invalid), cudaMemcpyDeviceToHost));
        if (invalid)
            throw std::runtime_error("nonfinite CUDA chart layer");
    }
}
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
    p.groups.ready = false; // the row groups follow the new modes at the next layer
}
namespace {
// The dense material product of a layer: x = Vt field with the radial correction, as before the
// factored operator. Leaves x in s.x and the radial correction in s.radial_x.
void chart_dense_product(ChartStorage &s, ChartPart &p, const ChartLayer &layer) {
    auto &shell = shell_storage();
    auto &d = device();
    const int n = p.n, q = p.q, nt = layer.nodes;
    const size_t nn = size_t(n) * n, qq = size_t(q) * q, qn = size_t(q) * n;
    const float one = 1.f, zero = 0.f;
    auto &timer = chart_timer();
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
    timer.mark("d_assemble");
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
    timer.mark("d_response_field");
    CHECK(cublasSgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, s.vt.p, n, s.field.p, n, &zero, s.x.p, n));
    timer.mark("d_product_full");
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
    timer.mark("d_product_radial");
}
// The chart update of the dense path from s.x and s.radial_x.
void chart_dense_update(ChartStorage &s, ChartPart &p) {
    auto &shell = shell_storage();
    const int n = p.n, q = p.q;
    const size_t nn = size_t(n) * n;
    shell.invalid.reserve(1);
    CHECK(cudaMemset(shell.invalid.p, 0, sizeof(int)));
    chart_update<<<chart_blocks(nn), 256>>>(s.modes.p, s.x.p, s.radial_x.p, n, q, p.regular.p, p.irregular.p,
                                            shell.invalid.p);
    CHECK(cudaGetLastError());
    int invalid = 0;
    CHECK(cudaMemcpy(&invalid, shell.invalid.p, sizeof(invalid), cudaMemcpyDeviceToHost));
    if (invalid)
        throw std::runtime_error("nonfinite CUDA chart layer");
    chart_timer().mark("d_update");
}
} // namespace
double cuda_chart_layer(int part, const std::vector<ChartMode> &modes, const ChartLayer &layer,
                        const std::vector<double> &fourier) {
    auto &s = chart_storage();
    auto &p = s.part[part];
    auto &timer = chart_timer();
    timer.mark("host_between_layers");
    chart_modes(s, p, modes);
    timer.mark("modes");
    double spread = 0.;
    if (layer.orthonormalize)
        spread = chart_orthonormalize(s, p);
    timer.mark("ortho");
    if (layer.new_weights) {
        std::vector<float> weights(fourier.begin(), fourier.end());
        upload_array(s.weights, weights);
    }
    const auto mode = chart_material();
    if (mode == ChartMaterial::dense) {
        chart_dense_product(s, p, layer);
        chart_dense_update(s, p);
        timer.print(part);
        return spread;
    }
    chart_groups(p, modes);
    const int nodes = layer.end - layer.begin;
    static const bool log = std::getenv("IITM_CHART_LOG") != nullptr;
    if (mode == ChartMaterial::compare) {
        chart_dense_product(s, p, layer);
        double difference[2] = {0., 0.};
        chart_factored_layer(s, p, layer, false, difference);
        std::fprintf(stderr, "chart factored check part %d n %d nodes %d groups %zu: x %.3e radial %.3e\n", part,
                     p.n, nodes, p.groups.m.size(), difference[0], difference[1]);
        chart_dense_update(s, p);
        return spread;
    }
    static int last_choice = -1;
    const bool factored = chart_use_factored(p, nodes);
    if (log && int(factored) != last_choice)
        std::fprintf(stderr, "chart material %s from n %d nodes %d groups %zu\n", factored ? "factored" : "dense",
                     p.n, nodes, p.groups.m.size());
    last_choice = int(factored);
    if (factored) {
        // The dense Vt, Vr and radial buffers are not needed; field and x stay (the
        // re-orthonormalization uses them), coupled and response are the factored path's scratch.
        for (auto *b : {&s.vt, &s.vr, &s.radial_field, &s.radial_x})
            b->release();
        chart_factored_layer(s, p, layer, true, nullptr);
    } else {
        s.release_factored();
        chart_dense_product(s, p, layer);
        chart_dense_update(s, p);
    }
    timer.print(part);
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
    s.release_factored();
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

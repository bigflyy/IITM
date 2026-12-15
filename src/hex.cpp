#include "dense_layer.hpp"
// Invariant imbedding of a homogeneous regular hexagonal prism, in units k=1.
// Derived from the shell recursion of TransitionMatrices.jl (see accompanying MIT notice).
#include "special.hpp"
#ifdef WITH_CUDA
#include "fast_cuda.hpp"
#endif
#include <chrono>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <sys/file.h>
#include <unistd.h>
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
struct Geometry {
    double side, apothem, halfheight, index;
    double kappa = 0.;
    bool face_normal = false;
    int polar_nodes = 0;
};
// A panel always starts from the same Gauss rule on [0,1] for its node count.
const Grid &unit_panel(int nodes) {
    struct Entry {
        int count = 0;
        Grid rule;
    };
    static thread_local std::array<Entry,64> rules;
    auto &entry = rules[nodes % rules.size()];
    if (entry.count != nodes) {
        entry.rule = gauss(nodes, 0, 1);
        entry.count = nodes;
    }
    return entry.rule;
}
// Composite quadrature. Put interfaces on panel boundaries and smooth the polar
// endpoints where the arc on a sphere first meets a vertex or face of the solid.
// count_cuts, when given, are the cuts the node count of each panel is taken from
// (same number and order as cuts); the nodes themselves follow cuts.
Grid panels(int count, std::vector<double> cuts, bool smooth, bool midpoint = false,
            std::vector<double> count_cuts = {}) {
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    if (!count_cuts.empty()) {
        std::sort(count_cuts.begin(), count_cuts.end());
        count_cuts.erase(std::unique(count_cuts.begin(), count_cuts.end()), count_cuts.end());
        if (count_cuts.size() != cuts.size())
            throw std::runtime_error("count cuts do not match the panel cuts");
    } else {
        count_cuts = cuts;
    }
    int n = int(cuts.size()) - 1;
    if (n < 1 || count < 2 * n)
        throw std::runtime_error("too few quadrature nodes for panels");
    int remaining = count - 2 * n, assigned = 0;
    Grid g;
    for (int j = 0; j < n; j++) {
        int cumulative = std::lround(remaining * (count_cuts[j + 1] - count_cuts.front()) /
                                     (count_cuts.back() - count_cuts.front()));
        int nodes = 2 + cumulative - assigned;
        assigned = cumulative;
        double width = cuts[j + 1] - cuts[j];
        if (midpoint) {
            const double step = width / nodes;
            for (int t = 0; t < nodes; ++t) {
                g.x.push_back(cuts[j] + (t + .5) * step);
                g.w.push_back(step);
            }
            continue;
        }
        const auto &local = unit_panel(nodes);
        for (int t = 0; t < nodes; t++) {
            double u = local.x[t], jac = width;
            if (smooth) {
                jac *= .5 * M_PI * std::sin(M_PI * u);
                u = std::pow(std::sin(.5 * M_PI * u), 2);
            }
            double x = cuts[j] + width * u;
            g.x.push_back(x);
            g.w.push_back(jac * local.w[t]);
        }
    }
    return g;
}
// Allocate polar panels by angular width. At high degree the waves oscillate in
// theta, including near the poles where a small interval in cos(theta) can cover
// many angular wavelengths. The integration measure remains d(cos(theta)).
Grid normal_polar_panels(int count, std::vector<double> cuts) {
    for (double &mu : cuts)
        mu = std::acos(std::clamp(-mu, -1., 1.));
    auto grid = panels(count, cuts, true);
    for (size_t i = 0; i < grid.x.size(); ++i) {
        const double theta = grid.x[i];
        grid.w[i] *= std::sin(theta);
        grid.x[i] = -std::cos(theta);
    }
    return grid;
}
// Radii where the sphere meets a face, an edge or a vertex of the column: the
// radial panel boundaries of the fitted and midpoint rules.
std::vector<double> radial_cuts(const Geometry &g) {
    const double rmin = std::min(g.halfheight, g.apothem), hi = std::hypot(g.side, g.halfheight);
    std::vector<double> cuts{rmin, hi};
    for (double r : {g.side, g.halfheight, std::hypot(g.apothem, g.halfheight)})
        if (r > rmin && r < hi)
            cuts.push_back(r);
    std::sort(cuts.begin(), cuts.end());
    return cuts;
}
std::vector<double> polar_cuts(const Geometry &g, double r) {
    std::vector<double> cuts{-1., 0.};
    if (g.face_normal)
        for (double d : {g.side, g.apothem})
            cuts.push_back(-g.halfheight / std::hypot(g.halfheight, d));
    if (g.halfheight < r)
        cuts.push_back(-g.halfheight / r);
    for (double d : {g.side, g.apothem})
        if (d < r)
            cuts.push_back(-std::sqrt(std::max(0., 1 - d * d / (r * r))));
    return cuts;
}
Grid polar_grid(const Geometry &g, double r, int nt) {
    const auto cuts = polar_cuts(g, r);
    // IITM_POLAR_FROZEN=1: keep the node count of every polar panel constant inside the
    // radial panel that holds r, in proportion to the panel's largest width over that
    // radial panel. The default re-rounds the counts at every radius; the counts then
    // change inside radial panels (about 1750 times at ka = 200, nt = 1920), and the
    // material integrals jump there, which spoils the smooth h^2 error of the radial
    // midpoint rule. (Counts taken from the widths at the middle radius starve panels
    // that are narrow there: 12% off at ka = 20, nt = 192.)
    static const bool frozen = std::getenv("IITM_POLAR_FROZEN") && std::string(std::getenv("IITM_POLAR_FROZEN")) == "1";
    std::vector<double> count_cuts;
    if (frozen && !g.face_normal) {
        const auto rc = radial_cuts(g);
        size_t j = 0;
        while (j + 2 < rc.size() && r >= rc[j + 1])
            ++j;
        // Same polar cuts (same number, same order) at every radius inside the radial panel.
        std::vector<double> widest;
        const int samples = 64;
        for (int k = 0; k < samples; ++k) {
            auto c = polar_cuts(g, rc[j] + (rc[j + 1] - rc[j]) * (k + .5) / samples);
            std::sort(c.begin(), c.end());
            c.erase(std::unique(c.begin(), c.end()), c.end());
            if (widest.empty())
                widest.assign(c.size() - 1, 0.);
            if (c.size() - 1 != widest.size())
                throw std::runtime_error("polar panels change inside a radial panel");
            for (size_t p = 0; p + 1 < c.size(); ++p)
                widest[p] = std::max(widest[p], c[p + 1] - c[p]);
        }
        // panels() uses only differences of count_cuts: cumulative widest widths.
        count_cuts.push_back(0.);
        for (double w : widest)
            count_cuts.push_back(count_cuts.back() + w);
    }
    auto half = g.face_normal ? normal_polar_panels(nt / 2, cuts) : panels(nt / 2, cuts, true, false, count_cuts);
    // Keep the original panel abscissae and weights. Outside the prism all
    // material Fourier coefficients vanish, for every pair of modes.
    size_t kept = 0;
    for (size_t j = 0; j < half.x.size(); ++j) {
        const double x = half.x[j];
        if (std::abs(r * x) <= g.halfheight && r * std::sqrt(1 - x * x) < g.side) {
            half.x[kept] = x;
            half.w[kept] = half.w[j];
            ++kept;
        }
    }
    // A shell with no material can still use the ordinary zero-weight update.
    if (!kept)
        kept = 1;
    half.x.resize(kept);
    half.w.resize(kept);
    for (int j = int(kept) - 1; j >= 0; j--) {
        half.x.push_back(-half.x[j]);
        half.w.push_back(half.w[j]);
    }
    return half;
}
// Material Fourier coefficients depend only on m'-m. Exploit the analytic arc length.
std::vector<double> fourier(const Geometry &g, double r, const Grid &grid, int L) {
    int half = grid.x.size() / 2;
    std::vector<double> f(size_t(1 + 2 * L / 6) * half);
    for (int t = 0; t < half; t++) {
        double z = r * grid.x[t], rho = r * std::sqrt(1 - grid.x[t] * grid.x[t]), arc = 0;
        if (std::abs(z) <= g.halfheight && rho < g.side)
            arc = rho <= g.apothem ? M_PI / 6 : M_PI / 6 - std::acos(g.apothem / rho);
        f[t] = grid.w[t] * 2 * arc;
        // A complete circle has only the azimuthally constant harmonic.
        if (arc > 0 && rho > g.apothem)
            for (int q = 6; q <= 2 * L; q += 6)
                f[size_t(q / 6) * half + t] = grid.w[t] * 2 * std::sin(q * arc) / q;
    }
    return f;
}
// A vertical reflection maps (l,m,p) to (-1)^p (l,-m,p). In the
// self-conjugate sectors m=0,3 mod 6, work in its orthonormal eigenbasis.
struct Basis {
    std::vector<Mode> ms;
    std::vector<int> original, mirror;
    int eigen;
    Matrix contact{0};  // Per-basis projected face-normal contact term.
};
Basis basis(const std::vector<Mode> &all, int eigen) {
    Basis out{{}, {}, {}, eigen};
    int offset = 0;
    for (int i = 0; i < int(all.size()); i++) {
        Mode v = all[i];
        if (eigen && (v.m < 0 || (v.m == 0 && (v.pol ? -1 : 1) != eigen)))
            continue;
        out.original.push_back(i);
        // Within each degree, consecutive m in this sector are six apart.
        out.mirror.push_back(eigen ? i - 2 * v.m / 6 : i);
        v.offset = offset;
        offset += v.components();
        out.ms.push_back(v);
    }
    return out;
}
inline double column_phase(const Basis &b, int j) { return b.eigen * (b.ms[j].pol ? -1. : 1.); }
inline double pair_norm(const Basis &b, int i, int j) {
    return b.eigen && ((b.ms[i].m == 0) != (b.ms[j].m == 0)) ? std::sqrt(2.) : 1.;
}
Matrix project(const Matrix &full, const Basis &b) {
    Matrix part(b.ms.size());
    for (int j = 0; j < part.n; j++)
        for (int i = 0; i < part.n; i++) {
            int r = b.original[i], c = b.original[j];
            Z v = full(r, c);
            if (b.ms[i].m && b.ms[j].m)
                v += column_phase(b, j) * full(r, b.mirror[j]);
            part(i, j) = pair_norm(b, i, j) * v;
        }
    return part;
}
void expand(Matrix &full, const Matrix &part, const Basis &b) {
    for (int j = 0; j < part.n; j++)
        for (int i = 0; i < part.n; i++) {
            int r = b.original[i], c = b.original[j], rr = b.mirror[i], cc = b.mirror[j];
            Z v = part(i, j) * ((r == rr) ? 1. : std::sqrt(.5)) * ((c == cc) ? 1. : std::sqrt(.5));
            full(r, c) += v;
            if (r != rr)
                full(rr, c) += column_phase(b, i) * v;
            if (c != cc)
                full(r, cc) += column_phase(b, j) * v;
            if (r != rr && c != cc)
                full(rr, cc) += column_phase(b, i) * column_phase(b, j) * v;
        }
}
std::pair<int, int> harmonic_support(const std::vector<double> &f, int nt) {
    int begin_harmonic = 0, end_harmonic = nt;
    if (f.size() > size_t(nt)) {
        // On the partial arcs the sixth harmonic is positive. Its support
        // contains every higher harmonic of a regular hexagon.
        while (begin_harmonic < nt && f[nt + begin_harmonic] == 0.)
            ++begin_harmonic;
        while (end_harmonic > begin_harmonic && f[nt + end_harmonic - 1] == 0.)
            --end_harmonic;
    }
    return {begin_harmonic, end_harmonic};
}
// Assemble the material entries for a range of outgoing modes. A material
// entry is diagonal in the local tangential/radial components, also after
// projecting onto either vertical-mirror eigenbasis.
template <class Scalar, class Consume>
void material_rows_eps(const Basis &bset, const Angular &a, const std::vector<double> &f,
                   const std::vector<double> &norm, Scalar epsilon, double r, double dr, int first,
                   int last, Consume consume, bool symmetric = false) {
    const auto &ms = bset.ms;
    const int n = ms.size(), nt = a.half;
    const auto [begin_harmonic, end_harmonic] = harmonic_support(f, nt);
    const Z I(0, 1);
#pragma omp parallel for schedule(static)
    for (int slot = 0; slot < n; slot++) {
        // Pair short and long columns so static OpenMP chunks of the upper
        // triangle contain approximately the same number of matrix entries.
        const int j = !symmetric ? slot : (slot % 2 ? n - 1 - slot / 2 : slot / 2);
        for (int i = first; i < (symmetric ? std::min(last, j + 1) : last); i++) {
            const auto row = ms[i], col = ms[j];
            const double *fw = f.data() + size_t(std::abs(row.m - col.m) / 6) * nt;
            int pi = bset.original[i] * nt, pj = bset.original[j] * nt;
            double diag = 0, cross = 0, rad = 0;
            // The second term is U(i,-j), with the incoming mirror phase.
            int terms = (bset.eigen && row.m && col.m) ? 2 : 1;
            for (int term = 0; term < terms; term++) {
                if (term) {
                    fw = f.data() + size_t((row.m + col.m) / 6) * nt;
                    pj = bset.mirror[j] * nt;
                }
                const int start = fw == f.data() ? 0 : begin_harmonic;
                const int end = fw == f.data() ? nt : end_harmonic;
                double dd = 0, rr = 0, cc = 0;
                if (row.pol == col.pol) {
#pragma omp simd reduction(+ : dd, rr)
                    for (int t = start; t < end; t++) {
                        dd += fw[t] * (a.pi[pi + t] * a.pi[pj + t] + a.tau[pi + t] * a.tau[pj + t]);
                        rr += fw[t] * a.d[pi + t] * a.d[pj + t];
                    }
                } else {
#pragma omp simd reduction(+ : cc)
                    for (int t = start; t < end; t++)
                        cc += fw[t] * (a.pi[pi + t] * a.tau[pj + t] + a.tau[pi + t] * a.pi[pj + t]);
                }
                double sign = term ? column_phase(bset, j) : 1.;
                diag += sign * dd;
                rad += sign * rr;
                cross += sign * cc;
            }
            Scalar scale =
                pair_norm(bset, i, j) * dr * r * r * (epsilon - 1.) * 6. / M_PI * norm[i] * norm[j];
            Z u[2][2]{};
            u[0][0] = scale * (row.pol == col.pol ? Z(diag) : ((row.pol == 0 ? -I : I) * cross));
            if (row.pol && col.pol)
                u[1][1] = scale * rad * std::sqrt(double(row.l * (row.l + 1)) * double(col.l * (col.l + 1))) /
                          epsilon;
            consume(i, j, u[0][0], u[1][1]);
        }
    }
}

template <class Consume>
void material_rows(const Basis &bset, const Angular &a, const std::vector<double> &f,
                   const std::vector<double> &norm, const Geometry &g, double r, double dr, int first,
                   int last, Consume consume, bool symmetric = false) {
    if (g.kappa == 0.) {
        material_rows_eps(bset,a,f,norm,g.index*g.index,r,dr,first,last,consume,symmetric);
    } else {
        const Z n(g.index,g.kappa);
        material_rows_eps(bset,a,f,norm,n*n,r,dr,first,last,consume,symmetric);
    }
}

#include "standing.hpp"
#include "prism_normal.hpp"

#ifdef WITH_CUDA
#include "chart_cuda.hpp"
// Largest violation of energy conservation over the incident columns.
double lossless_defect(const Matrix &t) {
    const int n = t.n;
    double defect = 0.;
#pragma omp parallel for reduction(max : defect) schedule(static)
    for (int j = 0; j < n; ++j) {
        double power = 0.;
        for (int i = 0; i < n; ++i)
            power += std::norm(t(i, j));
        defect = std::max(defect, std::abs(power + t(j, j).real()) / (1. + power));
    }
    return defect;
}
// Host side of the device chart: row ordering, row scales, and the
// conversions between the chart and the T-matrix of one basis.
struct DeviceChart {
    int part = 0, q = 0, marched = 0;
    bool active = false;
    std::vector<int> order;    // device row -> mode of the basis, electric modes first
    std::vector<double> scale; // power-of-two row scale of every mode
    std::vector<char> adopt;   // modes added by promote: take the first balanced scale without a shift
    std::vector<Wave> waves;   // radial functions of the last layer
    double spread = 0.;        // largest Cholesky pivot ratio seen

    double radius = 0.;
    // Row scale s of a mode: the chart stores A_p/s and B_p s for the physical
    // regular and irregular coefficients. With s = |h| (the CPU choice) an
    // evanescent row has y/s ~ 1, so the material term (dr r^2 (eps-1) ~ 10^3 at
    // ka = 200) moves its regular coefficient by thousands per layer while j s A
    // hardly enters the field: FP32 loses the chart within a few layers.
    // s = sqrt(|y|/|j|) gives j s = y/s and keeps every row's change of order dr.
    // Propagating modes keep s = 1; both choices meet at the turning point.
    double balance(const Mode &v, const Wave &w) const {
        static const bool hankel = std::getenv("IITM_CHART_SCALE") &&
                                   std::string(std::getenv("IITM_CHART_SCALE")) == "hankel";
        if (hankel)
            return std::ldexp(1., std::ilogb(std::max({1., std::abs(w.h[0]), std::abs(w.h[1])})));
        const double regular = std::max(std::abs(w.j[0]), std::abs(w.j[1]));
        const double irregular = std::max(std::abs(w.h[0].imag()), std::abs(w.h[1].imag()));
        if (!(v.l + .5 > radius && irregular > regular && regular > 0.))
            return 1.;
        return std::ldexp(1., std::ilogb(std::sqrt(irregular / regular)));
    }
    std::vector<ChartMode> modes(const Basis &b, bool rescale) {
        const int n = order.size();
        std::vector<ChartMode> out(n);
        for (int d = 0; d < n; ++d) {
            const int i = order[d];
            const auto v = b.ms[i];
            const auto &w = waves[i];
            auto &o = out[d];
            o.shift = 0;
            if (rescale) {
                const double fresh = balance(v, w);
                // An added mode's column is its own regular wave; any column scale is allowed, so it
                // takes the balanced row scale directly. Shifting its unit entry by the scale ratio
                // (up to 2^-229 for order 340 at r = 157, ka = 200) would underflow FP32 to zero.
                const bool added = i < int(adopt.size()) && adopt[i];
                o.shift = added ? 0 : std::ilogb(scale[i]) - std::ilogb(fresh);
                scale[i] = fresh;
            }
            const double s = scale[i];
            o.m = v.m;
            o.pol = v.pol;
            o.index = b.original[i];
            o.mirror = b.mirror[i];
            o.jt = float(w.j[0] * s);
            o.yt = float(w.h[0].imag() / s);
            o.jr = v.pol ? float(w.j[1] * s) : 0.f;
            o.yr = v.pol ? float(w.h[1].imag() / s) : 0.f;
            o.c = v.pol ? float(.5 * (w.j[0] * w.h[1].imag() - w.h[0].imag() * w.j[1])) : 0.f;
            o.norm = std::sqrt((2. * v.l + 1) / (2. * v.l * (v.l + 1)));
            o.momentum = std::sqrt(double(v.l) * (v.l + 1));
            o.weight = float((1. / s) / s);
        }
        if (rescale)
            adopt.clear();
        return out;
    }
    void set_order(const Basis &b) {
        const int n = b.ms.size();
        order.clear();
        for (int pol : {1, 0})
            for (int i = 0; i < n; ++i)
                if (b.ms[i].pol == pol)
                    order.push_back(i);
        q = 0;
        for (const auto &v : b.ms)
            q += v.pol;
    }
    // Pairs of equal azimuthal index, for the complete-circle part of the material.
    std::vector<int> same_m_pairs(const Basis &b) const {
        const int n = order.size();
        std::map<int, std::vector<int>> by_m;
        for (int d = 0; d < n; ++d)
            by_m[b.ms[order[d]].m].push_back(d);
        std::vector<int> pairs;
        for (const auto &group : by_m)
            for (size_t x = 0; x < group.second.size(); ++x)
                for (size_t y = x; y < group.second.size(); ++y) {
                    pairs.push_back(group.second[x]);
                    pairs.push_back(group.second[y]);
                }
        return pairs;
    }
    void upload(const StandingBlock &chart, const Basis &b) {
        const int n = b.ms.size();
        set_order(b);
        basis = &b;
        scale = chart.scale;
        adopt.clear();
        std::vector<float> regular(size_t(n) * n), irregular(size_t(n) * n);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n; ++j)
            for (int d = 0; d < n; ++d) {
                regular[size_t(j) * n + d] = float(chart.regular(order[d], j));
                irregular[size_t(j) * n + d] = float(chart.irregular(order[d], j));
            }
        cuda_chart_upload(part, n, q, regular, irregular, same_m_pairs(b));
        active = true;
        marched = 0;
    }
    // Real parts of the complex solutions span the same space for a lossless T.
    // The first device layer orthonormalizes the chart.
    void start(Matrix &t, const Basis &b, double r) {
        waves = modal_waves(b.ms, r);
        StandingBlock chart;
        chart.initialize(t, b, waves, false, .375);
        std::vector<Z>().swap(t.a);
        upload(chart, b);
    }
    // Layers since the last orthonormalization, and the current interval. The
    // interval adapts to the measured conditioning: thick layers or strongly
    // evanescent modes can make the FP32 Gram matrix indefinite within a few layers.
    int since = 0, interval = 0;
    void layer(const Basis &b, const Geometry &g, const std::vector<double> &f, int half, double r, double dr,
               bool new_weights, int ortho_every) {
        waves = modal_waves(b.ms, r);
        radius = r;
        const auto support = harmonic_support(f, half);
        if (!interval)
            interval = ortho_every;
        const bool orthonormalize = marched == 0 || since >= interval;
        ChartLayer layer{b.eigen, half, support.first, support.second,
                         dr * r * r * (g.index * g.index - 1.) * 6. / M_PI, 1. / (g.index * g.index),
                         new_weights, orthonormalize};
        const double ratio = cuda_chart_layer(part, modes(b, true), layer, f);
        if (orthonormalize) {
            // ratio = largest / smallest Cholesky pivot, the condition number of the chart.
            if (ratio > 64. && interval > 1)
                interval /= 2;
            else if (ratio < 8. && interval < ortho_every)
                interval *= 2;
            if (std::getenv("IITM_CHART_LOG"))
                std::clog << "chart part " << part << " layer " << marched << " condition " << ratio
                          << " next interval " << interval << '\n';
            since = 1;
        } else
            ++since;
        spread = std::max(spread, ratio);
        ++marched;
    }
    void download(StandingBlock &chart, const Basis &b) {
        const int n = order.size();
        std::vector<float> regular, irregular;
        spread = std::max(spread, cuda_chart_download(part, modes(b, false), regular, irregular));
        chart.scale = scale;
        chart.regular = RealArray(n, n);
        chart.irregular = RealArray(n, n);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n; ++j)
            for (int d = 0; d < n; ++d) {
                chart.regular(order[d], j) = regular[size_t(j) * n + d];
                chart.irregular(order[d], j) = irregular[size_t(j) * n + d];
            }
    }
    // The chart file continues a march exactly; a T checkpoint loses the FP32 detail.
    void save(const fs::path &path, const std::string &key) {
        std::vector<float> regular, irregular;
        spread = std::max(spread, cuda_chart_download(part, modes(b_cache(), false), regular, irregular));
        fs::path temp = path;
        temp += ".tmp";
        std::ofstream out(temp, std::ios::binary);
        out << key << '\n' << order.size() << '\n';
        out.write(reinterpret_cast<const char *>(scale.data()), scale.size() * sizeof(double));
        out.write(reinterpret_cast<const char *>(regular.data()), regular.size() * sizeof(float));
        out.write(reinterpret_cast<const char *>(irregular.data()), irregular.size() * sizeof(float));
        out.close();
        if (!out)
            throw std::runtime_error("chart checkpoint write failed");
        fs::rename(temp, path);
    }
    bool restore(const fs::path &path, const std::string &key, const Basis &b) {
        std::ifstream in(path, std::ios::binary);
        std::string header, count;
        if (!std::getline(in, header) || header != key || !std::getline(in, count) ||
            std::stoul(count) != b.ms.size())
            return false;
        const size_t n = b.ms.size();
        if (fs::file_size(path) != size_t(in.tellg()) + n * sizeof(double) + 2 * n * n * sizeof(float))
            return false;
        StandingBlock chart;
        chart.scale.resize(n);
        std::vector<float> regular(n * n), irregular(n * n);
        in.read(reinterpret_cast<char *>(chart.scale.data()), n * sizeof(double));
        in.read(reinterpret_cast<char *>(regular.data()), regular.size() * sizeof(float));
        in.read(reinterpret_cast<char *>(irregular.data()), irregular.size() * sizeof(float));
        if (!in)
            return false;
        set_order(b);
        scale = chart.scale;
        adopt.clear();
        cuda_chart_upload(part, int(n), q, regular, irregular, same_m_pairs(b));
        active = true;
        marched = 1; // the saved chart is orthonormal
        since = 1;
        interval = 1; // relearn the interval after a restart
        basis = &b;
        return true;
    }
    // A chart of a lower order continues at the next stage. Like the T promotion
    // of the driver, the old solutions have no component on the added modes and
    // each added mode starts as its own regular wave, so the step is exact.
    bool promote(const fs::path &path, const std::vector<std::string> &now, int layer, long long stamp,
                 const Basis &b) {
        std::ifstream in(path, std::ios::binary);
        std::string header, count;
        if (!std::getline(in, header) || !std::getline(in, count))
            return false;
        std::istringstream fields(header);
        std::vector<std::string> saved;
        for (std::string token; fields >> token;)
            saved.push_back(token);
        // IITMCH1 part tag ka index aspect L nr nt sector parity n layer stamp
        if (saved.size() != 14 || now.size() != 10 || saved[0] != "IITMCH1" || saved[1] != std::to_string(part) ||
            saved[12] != std::to_string(layer) || saved[13] != std::to_string(stamp))
            return false;
        for (int k : {0, 1, 2, 3, 5, 6, 7, 8})
            if (saved[2 + k] != now[k])
                return false;
        // The key counts the whole sector; a mirror part holds only its own modes.
        const int old_order = std::stoi(saved[6]), n_old = std::stoi(count);
        const int n = b.ms.size();
        if (old_order >= std::stoi(now[4]) || n_old >= n ||
            fs::file_size(path) != size_t(in.tellg()) + size_t(n_old) * sizeof(double) +
                                         2 * size_t(n_old) * n_old * sizeof(float))
            return false;
        // Degree-first ordering: the old basis is the prefix of modes with l <= old order.
        for (int i = 0; i < n; ++i)
            if ((b.ms[i].l <= old_order) != (i < n_old))
                return false;
        std::vector<double> old_scale(n_old);
        std::vector<float> old_regular(size_t(n_old) * n_old), old_irregular(size_t(n_old) * n_old);
        in.read(reinterpret_cast<char *>(old_scale.data()), n_old * sizeof(double));
        in.read(reinterpret_cast<char *>(old_regular.data()), old_regular.size() * sizeof(float));
        in.read(reinterpret_cast<char *>(old_irregular.data()), old_irregular.size() * sizeof(float));
        if (!in)
            return false;
        std::vector<int> old_row(n_old); // basis index -> row of the old device order
        int row = 0;
        for (int pol : {1, 0})
            for (int i = 0; i < n_old; ++i)
                if (b.ms[i].pol == pol)
                    old_row[i] = row++;
        set_order(b);
        scale.assign(n, 1.);
        std::copy(old_scale.begin(), old_scale.end(), scale.begin());
        std::vector<float> regular(size_t(n) * n, 0.f), irregular(size_t(n) * n, 0.f);
        std::vector<int> new_row(n);
        for (int d = 0; d < n; ++d)
            new_row[order[d]] = d;
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n_old; ++j)
            for (int i = 0; i < n_old; ++i) {
                regular[size_t(j) * n + new_row[i]] = old_regular[size_t(j) * n_old + old_row[i]];
                irregular[size_t(j) * n + new_row[i]] = old_irregular[size_t(j) * n_old + old_row[i]];
            }
        adopt.assign(n, 0);
        for (int k = n_old; k < n; ++k) {
            regular[size_t(k) * n + new_row[k]] = 1.f;
            adopt[k] = 1;
        }
        cuda_chart_upload(part, n, q, regular, irregular, same_m_pairs(b));
        active = true;
        marched = 0; // orthonormalize once with the added columns
        since = 0;
        interval = 1;
        basis = &b;
        return true;
    }
    const Basis *basis = nullptr;
    const Basis &b_cache() const { return *basis; }
    void finish(Matrix &t, const Basis &b, bool fp64) {
        const int n = order.size();
        std::vector<float> y;
        spread = std::max(spread, cuda_chart_matrix(part, modes(b, false), y, fp64));
        t.n = n;
        t.a.assign(size_t(n) * n, Z());
        const Z I(0, 1);
#pragma omp parallel for schedule(static)
        for (int e = 0; e < n; ++e)
            for (int d = 0; d < n; ++d) {
                const int i = order[d], j = order[e];
                const size_t at = 2 * (size_t(d) * n + e);
                const Z v(y[at], y[at + 1]);
                const Z pi = b.ms[i].pol ? I : Z(1), pj = b.ms[j].pol ? I : Z(1);
                t(i, j) = (pi * v * std::conj(pj) / scale[i]) / scale[j];
            }
    }
};
#endif

// Let V=wU and let H,J be the block-diagonal outgoing and regular waves.
// For all incident modes together, solve for X from
//   (I - VG - i VH T H^t) X = VJ + VH T.
// Then T_new = T (I + i H^t X) + i J^t X.
// This is the Woodbury form of the two-solve layer update. Transposes are
// bilinear (no complex conjugation). Only n right-hand sides are necessary.
void action_layer(Matrix &T, const Basis &bset, const Geometry &g, const Angular &a,
                  const std::vector<double> &f, const std::vector<double> &norm,
                  const std::vector<Wave> &waves, double r, double dr) {
    const auto &ms = bset.ms;
    const int n = T.n, k = ms.back().offset + ms.back().components();
    const Z I(0, 1);
    Matrix rhs(k, n);
    {
        Matrix den(k);
        // Keep VH and its product with T only for this strip of rows.
        constexpr int tile = 384;
        for (int first = 0; first < n; first += tile) {
            int last = std::min(n, first + tile), base = ms[first].offset;
            int rows = (last == n ? k : ms[last].offset) - base;
            Matrix vh(rows, n), feedback(rows, n);
            material_rows(bset, a, f, norm, g, r, dr, first, last, [&](int i, int j, Z tangential, Z radial) {
                const auto row = ms[i], col = ms[j];
                const auto &w = waves[j];
                for (int h = 0; h < row.components(); h++) {
                    int raw = row.offset + h;
                    Z v = (h == 0 ? tangential : radial);
                    if (h < col.components()) {
                        rhs(raw, j) = v * w.j[h];
                        vh(raw - base, j) = v * w.h[h];
                    }
                    for (int b = 0; b < col.components(); b++)
                        den(raw, col.offset + b) = Z(i == j && h == b) - v * w.g[h][b];
                }
            });
            product(vh, T, feedback, 1., 0.);
#pragma omp parallel for schedule(static)
            for (int j = 0; j < n; j++) {
                const auto &w = waves[j];
                int off = ms[j].offset;
                for (int t = 0; t < rows; t++) {
                    Z z = feedback(t, j);
                    rhs(base + t, j) += z;
                    for (int b = 0; b < ms[j].components(); b++)
                        den(base + t, off + b) -= I * z * w.h[b];
                }
            }
        }
        solve(den, rhs, false);
    }
    Matrix outgoing(n), next(n);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            Z hx = 0, jx = 0;
            for (int h = 0; h < ms[i].components(); h++) {
                Z x = rhs(ms[i].offset + h, j);
                hx += waves[i].h[h] * x;
                jx += waves[i].j[h] * x;
            }
            outgoing(i, j) = Z(i == j) + I * hx;
            next(i, j) = I * jx;
        }
    product(T, outgoing, next, 1., 1.);
    T.a.swap(next.a);
}
bool layer(Matrix &T, Basis &bset, const Geometry &g, const Grid &theta, const Angular &a, int L,
           double r, double dr, bool gpu, bool resident, bool first_layer, bool checkpoint, bool reuse_angles) {
    if (g.face_normal) {
        prism_trace(T, bset, g, theta, a, L, r, dr, gpu);
        return true;
    }
    const auto &ms = bset.ms;
    const Z I(0, 1);
    const int n = T.n, k = ms.back().offset + ms.back().components();
    const auto f = fourier(g, r, theta, L);
    auto waves = modal_waves(ms, r);
    std::vector<double> norm(n);
    for (int i = 0; i < n; i++) {
        int l = ms[i].l;
        norm[i] = std::sqrt((2. * l + 1) / (2. * l * (l + 1)));
    }
#ifdef WITH_CUDA
    if (gpu && std::getenv("IITM_FAST_LAYERS") && !std::getenv("IITM_CUDA_REFERENCE")) {
        std::vector<ShellMode> modes(n);
        for (int i = 0; i < n; i++) {
            const auto v = ms[i];
            const auto &wave = waves[i];
            auto &m = modes[i];
            m.m = v.m;
            m.pol = v.pol;
            m.off = v.offset;
            m.index = bset.original[i];
            m.mirror = bset.mirror[i];
            m.norm = norm[i];
            m.angular_momentum = std::sqrt(double(v.l) * (v.l + 1));
            const double hmax = std::max({1., std::abs(wave.h[0]), std::abs(wave.h[1])});
            m.scale = std::ldexp(1., std::ilogb(hmax));
            for (int h = 0; h < 2; h++) {
                m.j[h] = wave.j[h] * m.scale;
                m.hr[h] = wave.h[h].real() / m.scale;
                m.hi[h] = wave.h[h].imag() / m.scale;
                for (int c = 0; c < 2; c++) {
                    m.gr[2 * h + c] = wave.g[h][c].real();
                    m.gi[2 * h + c] = wave.g[h][c].imag();
                }
            }
        }
        const auto [begin, end] = harmonic_support(f, a.half);
        return cuda_shell_action(T, modes, k, bset.eigen, a.pi, a.tau, a.d, f, a.half, begin, end,
                          dr * r * r * (g.index * g.index - 1) * 6 / M_PI, 1. / (g.index * g.index),
                          resident, first_layer, checkpoint, reuse_angles);
    }
#endif
    if (!gpu && !std::getenv("IITM_FULL_Q")) {
        action_layer(T, bset, g, a, f, norm, waves, r, dr);
        return true;
    }
    dense_layer(T, ms, waves, gpu, [&](auto consume) {
        material_rows(bset, a, f, norm, g, r, dr, 0, n, consume);
    });
    return true;
}
// A CPU worker can resume the balanced standing-wave columns directly between
// ordinary T-matrix checkpoints. Keep the last portable checkpoint until the
// whole packet has finished, including when a worker is interrupted.
void save_standing(const fs::path &path, const std::string &key, int layer, const StandingBlock &chart) {
    fs::path temp = path;
    temp += ".tmp";
    std::ofstream out(temp, std::ios::binary);
    out << key << '\n' << layer << ' ' << chart.regular.cols << '\n';
    for (const auto *v : {&chart.scale, &chart.regular.data, &chart.irregular.data})
        out.write(reinterpret_cast<const char *>(v->data()), v->size() * sizeof(double));
    out.close();
    if (!out)
        throw std::runtime_error("standing checkpoint write failed");
    fs::rename(temp, path);
}

int restore_standing(const fs::path &path, const std::string &key, int base, int stop,
                     Matrix &t, StandingBlock &chart) {
    std::ifstream in(path, std::ios::binary);
    std::string header, fields;
    if (!std::getline(in, header) || header != key)
        return base;
    int layer = 0, cols = 0;
    std::getline(in, fields);
    if (!(std::istringstream(fields) >> layer >> cols) || layer <= base || layer >= stop)
        return base;
    const int n = t.n;
    if ((cols != n && cols != 2 * n) ||
        fs::file_size(path) != size_t(in.tellg()) + sizeof(double) * size_t(n) * (1 + 2 * size_t(cols)))
        throw std::runtime_error("incomplete standing checkpoint " + path.string());
    std::vector<Z>().swap(t.a);
    chart.scale.resize(n);
    chart.regular = RealArray(n, cols);
    chart.irregular = RealArray(n, cols);
    for (auto *v : {&chart.scale, &chart.regular.data, &chart.irregular.data})
        if (!in.read(reinterpret_cast<char *>(v->data()), v->size() * sizeof(double)))
            throw std::runtime_error("standing checkpoint read failed");
    return layer;
}

struct FileLock {
    int fd;
    explicit FileLock(const fs::path &p) {
        fd = open(p.c_str(), O_RDWR | O_CREAT, 0644);
        if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB))
            throw std::runtime_error("sector already locked or unavailable");
    }
    ~FileLock() { close(fd); }
};
int main(int argc, char **argv) try {
    if (argc != 12 && argc != 13)
        throw std::runtime_error(
            "usage: ka index aspect L Nr Ntheta sector parity cpu|cuda folder stop_after_layer [fitted|midpoint]");
    double ka = std::stod(argv[1]), aspect = std::stod(argv[3]);
    const Z ri = material_index(argv[2]);
    if (ri.imag() && std::getenv("IITM_FAST_LAYERS"))
        throw std::invalid_argument("absorbing media require complex FP64 layers");
    int L = std::stoi(argv[4]), nr = std::stoi(argv[5]), nt = std::stoi(argv[6]);
    int sector = std::stoi(argv[7]), parity = std::stoi(argv[8]), stop = std::stoi(argv[11]);
    std::string backend = argv[9];
    if (!(ka > 0 && aspect > 0 && std::isfinite(ka + aspect)) || L < 1 || L > 368 || nr < 1 ||
        nt < 2 || nt % 2 || sector < 0 || sector > 5 || parity < 0 || parity > 1 ||
        (backend != "cpu" && backend != "cuda") || stop < 1)
        throw std::runtime_error("invalid parameters");
    if (L > 256 && (!std::getenv("IITM_FAST_LAYERS") || std::getenv("IITM_CUDA_REFERENCE") ||
                    std::getenv("IITM_FULL_Q") || std::getenv("IITM_COMPLEX_ACTION")))
        throw std::invalid_argument("large orders require --fast-layers");
    const char *selected_rule = std::getenv("IITM_LAYER_RULE");
    std::string rule = selected_rule ? selected_rule : "radial";
    if (rule != "radial" && rule != "face-normal")
        throw std::invalid_argument("unknown IITM_LAYER_RULE");
    const bool face_normal = rule == "face-normal";
    if (face_normal && !ri.imag())
        throw std::invalid_argument("face-normal layers require a passive absorbing index");
    bool fitted = argc == 13;
    const bool midpoint = fitted && std::string(argv[12]) == "midpoint";
    if (midpoint && (face_normal || ri.imag()))
        throw std::invalid_argument("midpoint radial panels require a lossless radial column");
    if (fitted && !midpoint && std::string(argv[12]) != "fitted")
        throw std::runtime_error("unknown quadrature");
    auto ms = modes(L, sector, parity);
    int n = int(ms.size());
    fs::path dir = argv[10];
    fs::create_directories(dir);
    const std::string id = "s" + std::to_string(sector) + "p" + std::to_string(parity);
    FileLock lock(dir / (id + ".lock"));
    double flat = ka * std::cbrt(4 * M_PI / (3 * (std::sqrt(3.) / 2) * aspect));
    Geometry g{flat / std::sqrt(3.), flat / 2, flat * aspect / 2, ri.real(), ri.imag(), face_normal, nt};
    // IITM_POLAR_FROZEN=1 (see polar_grid) is defined for the midpoint grid of a column: for a
    // plate the apothem radius is not a radial cut, so the polar panels change inside a radial panel.
    const bool polar_frozen = std::getenv("IITM_POLAR_FROZEN") && std::string(std::getenv("IITM_POLAR_FROZEN")) == "1";
    if (polar_frozen && (!midpoint || g.halfheight < g.apothem))
        throw std::invalid_argument("IITM_POLAR_FROZEN=1 needs the midpoint radial grid of a column (aspect >= 1)");
    // Format 4 = midpoint grid with frozen polar counts; a checkpoint of one polar rule is
    // never continued under the other.
    std::ostringstream key;
    key << std::setprecision(17) << (face_normal ? "IITMFAC" : "IITMHEX")
        << (midpoint ? (polar_frozen ? "4 " : "3 ") : (fitted ? "2 " : "1 ")) << ka << ' ' << index_token(ri) << ' ' << aspect
        << ' ' << L << ' ' << nr << ' ' << nt << ' ' << sector << ' ' << parity << ' ' << n;
    double rmin = std::min(g.halfheight, g.apothem);
    Grid radii, theta;
    if (fitted) {
        radii = panels(nr, radial_cuts(g), false, midpoint);
    } else {
        radii = gauss(nr, rmin, std::hypot(g.side, g.halfheight));
        theta = gauss(nt, -1, 1);
    }
    bool device_angles = false;
#ifdef WITH_CUDA
    device_angles = backend == "cuda" && std::getenv("IITM_FAST_LAYERS") &&
                    !std::getenv("IITM_CUDA_REFERENCE") && !std::getenv("IITM_HOST_ANGLES");
#endif
    Angular tab = fitted || device_angles ? Angular{} : angular(ms, theta);
    Matrix T(n);
    int done = 0;
    fs::path file = dir / (id + ".bin"), temp = dir / (id + ".tmp");
    if (fs::exists(file)) {
        std::ifstream in(file, std::ios::binary);
        std::string header, s;
        std::getline(in, header);
        std::getline(in, s);
        done = std::stoi(s);
        if (header != key.str() || done < 0 || done > nr ||
            !in.read(reinterpret_cast<char *>(T.a.data()), T.a.size() * sizeof(Z)) || in.peek() != EOF)
            throw std::runtime_error("incompatible or incomplete checkpoint " + file.string());
    } else {
        std::vector<std::array<Z, 2>> core(L + 1);
        for (int l = 1; l <= L; ++l)
            for (int pol = 0; pol < 2; ++pol)
                core[l][pol] = mie(l, pol, rmin, ri);
        for (int i = 0; i < n; i++)
            T(i, i) = core[ms[i].l][ms[i].pol];
    }
    bool split = (sector == 0 || sector == 3) && !std::getenv("IITM_FULL_SECTORS");
    auto first = basis(ms, split ? 1 : 0), second = split ? basis(ms, -1) : Basis{};
    Matrix plus(split ? project(T, first) : Matrix(0)), minus(split ? project(T, second) : Matrix(0));
    if (split)
        std::vector<Z>().swap(T.a);
    const bool standing = backend == "cpu" && std::getenv("IITM_FAST_LAYERS") &&
                          !std::getenv("IITM_FULL_Q") && !std::getenv("IITM_COMPLEX_ACTION");
    StandingBlock first_chart, second_chart;
    const char *period = std::getenv("IITM_CHECKPOINT_EVERY");
    const int checkpoint_every = period ? std::stoi(period) : 8;
    if (checkpoint_every < 1)
        throw std::invalid_argument("checkpoint interval must be positive");
    const fs::path work_file = dir / (id + ".standing");
    const bool native_packet = standing && (sector == 1 || sector == 2) &&
                               std::getenv("IITM_STANDING_PACKET");
    std::string work_key;
    const bool has_work = fs::exists(work_file);
    const fs::path work_temp = work_file.string() + ".tmp";
    const bool abandoned_temp = fs::exists(work_temp);
    if (native_packet) {
        const auto stamp = fs::exists(file) ? fs::last_write_time(file).time_since_epoch().count() : 0;
        work_key = "IITMST1 " + key.str() + " " + std::to_string(done) + " " + std::to_string(stamp);
        if (has_work)
            done = restore_standing(work_file, work_key, done, std::min(nr, stop), T, first_chart);
    }
    // A second FP64 matrix is required for interleaved mirror blocks. Bound
    // this extra allocation; larger mirror pairs use the host-backed path.
    const bool resident = !std::getenv("IITM_CUDA_HOST_MATRIX") &&
                          (!split || std::max(plus.n, minus.n) <= 4096);
    // Checkpoints fall every IITM_CHECKPOINT_EVERY layers counted from this layer. The device
    // chart counts from the first layer of the process, so a driver packet that starts at a
    // stage boundary writes one checkpoint at its end instead of one more in its middle.
    int checkpoint_from = 0;
#ifdef WITH_CUDA
    // Lossless radial layers can march in a real chart that stays on the device.
    bool chart_mode = device_angles && std::getenv("IITM_CUDA_CHART") && !std::getenv("IITM_CUDA_CHART_OFF") &&
                      !face_normal && !ri.imag();
    // Largest re-orthonormalization interval of the chart (DeviceChart::layer halves it when the chart's
    // condition passes 64). Default 8 since 2026-12-15: at ka = 200, L = 200, 600 layers, the FP64-finished
    // block is 6.7e-6 off FP64 at 8 against 7.1e-6 at 4, and a full ka = 200 block on the RTX 3090 Ti takes
    // 23.4 min instead of 27.9 (one re-orthonormalization costs about 2.7 s at order 368).
    const int chart_ortho = std::getenv("IITM_CHART_ORTHO") ? std::stoi(std::getenv("IITM_CHART_ORTHO")) : 8;
    if (chart_ortho < 1)
        throw std::invalid_argument("IITM_CHART_ORTHO must be positive");
    // Precision of the chart -> T conversion. The complex FP32 LU is about 6x off the march
    // itself at ka = 200 (9e-5 vs 1.4e-5 after 120 layers, L = 200); the FP64 solve costs
    // about 6x the FP32 one. "final" (default) uses FP64 only for the block's finished T,
    // which the average reads; a later process continues from the chart file saved beside
    // every other T checkpoint, not from that T.
    const std::string chart_finish = std::getenv("IITM_CHART_FINISH") ? std::getenv("IITM_CHART_FINISH") : "final";
    if (chart_finish != "final" && chart_finish != "fp64" && chart_finish != "fp32")
        throw std::invalid_argument("IITM_CHART_FINISH expects final, fp64 or fp32");
    DeviceChart charts[2];
    charts[1].part = 1;
    // A chart file continues the march when it belongs to this exact T checkpoint: it names the
    // layer it was saved at and the file time of the T checkpoint it continues. A chart-only save
    // (IITM_CHART_SAVE_EVERY) names a later layer than the T checkpoint, which is unchanged since.
    auto chart_key = [&](int part, int layer) {
        const auto stamp = fs::exists(file) ? fs::last_write_time(file).time_since_epoch().count() : 0;
        return "IITMCH1 " + std::to_string(part) + " " + key.str() + " " + std::to_string(layer) + " " +
               std::to_string(stamp);
    };
    auto chart_file = [&](int part) { return dir / (id + ".chart" + std::to_string(part)); };
    // The layer of a chart-only save that continues the current T checkpoint, or -1.
    auto saved_chart_layer = [&](int part) {
        std::ifstream in(chart_file(part), std::ios::binary);
        std::string header;
        if (!std::getline(in, header))
            return -1;
        const std::string head = "IITMCH1 " + std::to_string(part) + " " + key.str() + " ";
        if (header.compare(0, head.size(), head))
            return -1;
        std::istringstream rest(header.substr(head.size()));
        long long layer = -1;
        std::string stamp;
        if (!(rest >> layer >> stamp) || layer <= done || layer >= std::min(nr, stop) ||
            header != chart_key(part, int(layer)))
            return -1;
        return int(layer);
    };
    const int chart_save = std::getenv("IITM_CHART_SAVE_EVERY") ? std::stoi(std::getenv("IITM_CHART_SAVE_EVERY")) : 0;
    if (chart_save < 0)
        throw std::invalid_argument("IITM_CHART_SAVE_EVERY must not be negative");
    bool restored = false;
    if (chart_mode && done < std::min(nr, stop)) {
        const int later = saved_chart_layer(0);
        if (later > done && (!split || saved_chart_layer(1) == later)) {
            restored = split ? charts[0].restore(chart_file(0), chart_key(0, later), first) &&
                                   charts[1].restore(chart_file(1), chart_key(1, later), second)
                             : charts[0].restore(chart_file(0), chart_key(0, later), first);
            if (restored) {
                std::clog << "chart-only save continues at layer " << later << " (T checkpoint at " << done
                          << ")\n";
                done = later;
            }
        }
        if (!restored && done > 0)
            restored = split ? charts[0].restore(chart_file(0), chart_key(0, done), first) &&
                                   charts[1].restore(chart_file(1), chart_key(1, done), second)
                             : charts[0].restore(chart_file(0), chart_key(0, done), first);
        if (!restored)
            charts[0].active = charts[1].active = false;
        const char *from = std::getenv("IITM_CHART_FROM");
        if (!restored && from && done > 0) {
            // The driver names the folder of the previous stage when it promotes a block.
            const fs::path previous = fs::path(from) / (id + ".bin");
            std::vector<std::string> now;
            std::istringstream fields(key.str());
            for (std::string token; fields >> token;)
                now.push_back(token);
            if (fs::exists(previous)) {
                const long long stamp = fs::last_write_time(previous).time_since_epoch().count();
                auto old_file = [&](int part) { return fs::path(from) / (id + ".chart" + std::to_string(part)); };
                restored = charts[0].promote(old_file(0), now, done, stamp, first) &&
                           (!split || charts[1].promote(old_file(1), now, done, stamp, second));
                if (!restored)
                    charts[0].active = charts[1].active = false;
                std::clog << "chart of the previous stage " << (restored ? "promoted" : "not usable") << '\n';
            }
        }
        if (!restored && done > 0)
            std::clog << "chart file not usable at layer " << done << '\n';
        else if (restored)
            std::clog << "chart continues at layer " << done << '\n';
    }
    if (chart_mode && !restored && done < std::min(nr, stop)) {
        // A real chart represents an energy-conserving T-matrix only.
        const double defect = split ? std::max(lossless_defect(plus), lossless_defect(minus)) : lossless_defect(T);
        const char *limit = std::getenv("IITM_CHART_MAX_DEFECT");
        const double max_defect = limit ? std::stod(limit) : 1e-5;
        std::clog << "chart start defect " << defect << '\n';
        if (defect > max_defect) {
            std::clog << "chart mode needs a lossless checkpoint (defect " << defect
                      << "); using the standard CUDA layers\n";
            chart_mode = false;
        }
    }
    checkpoint_from = chart_mode ? done : 0;
#endif
    for (int rad = done; rad < std::min(nr, stop); rad++) {
        auto tic = Clock::now();
        if (fitted)
            theta = polar_grid(g, radii.x[rad], nt);
#ifdef WITH_CUDA
        if (device_angles) {
            tab.half = int(theta.x.size()) / 2;
            if (fitted || rad == done)
                cuda_prepare_angular(theta.x, L, sector, n, rad == done);
        } else
#endif
        if (fitted)
            tab = angular(ms, theta);
        const bool checkpoint =
            (rad + 1 - checkpoint_from) % checkpoint_every == 0 || rad + 1 == std::min(nr, stop);
        const bool save_work = native_packet && checkpoint && rad + 1 < std::min(nr, stop);
        auto advance = [&](Matrix &part, Basis &b, StandingBlock &chart) {
            if (standing && part.n) {
                chart.advance(part, b, g, theta, tab, L, radii.x[rad], radii.w[rad]);
                if (save_work) {
                    save_standing(work_file, work_key, rad + 1, chart);
                    return;
                }
                if (checkpoint)
                    chart.finish(part, b);
                else
                    return;
            } else if (part.n) {
                const bool on_host = layer(part, b, g, theta, tab, L, radii.x[rad], radii.w[rad],
                                           backend == "cuda", resident, rad == done, checkpoint,
                                           split && b.eigen < 0 && plus.n > 0);
                if (!on_host)
                    return;
            }
            for (Z v : part.a)
                if (!std::isfinite(v.real()) || !std::isfinite(v.imag()))
                    throw std::runtime_error("nonfinite layer");
        };
#ifdef WITH_CUDA
        if (chart_mode) {
            const auto f = fourier(g, radii.x[rad], theta, L);
            int id = 0;
            bool weights_sent = false;
            auto march = [&](Matrix &part, Basis &b) {
                auto &chart = charts[id];
                if (part.n) {
                    if (!chart.active)
                        chart.start(part, b, radii.x[rad]);
                    try {
                        chart.layer(b, g, f, tab.half, radii.x[rad], radii.w[rad], !weights_sent, chart_ortho);
                    } catch (const std::runtime_error &e) {
                        if (std::string(e.what()).find("chart Gram") == std::string::npos)
                            throw;
                        // The FP32 chart lost its basis. Run this packet again on the
                        // standard CUDA layers from the last T checkpoint.
                        std::clog << e.what() << "; this process continues on the standard CUDA layers\n";
                        setenv("IITM_CUDA_CHART_OFF", "1", 1);
                        close(lock.fd);
                        execv("/proc/self/exe", argv);
                        throw std::runtime_error("cannot restart on the standard CUDA layers");
                    }
                    weights_sent = true;
                    if (checkpoint) {
                        chart.finish(part, b, chart_finish == "fp64" || (chart_finish == "final" && rad + 1 == nr));
                        for (Z v : part.a)
                            if (!std::isfinite(v.real()) || !std::isfinite(v.imag()))
                                throw std::runtime_error("nonfinite chart checkpoint");
                    }
                }
                ++id;
            };
            if (split) {
                march(plus, first);
                march(minus, second);
            } else
                march(T, first);
            // Chart-only save: a restart continues here without the T conversion and the T file.
            if (chart_save && !checkpoint && (rad + 1 - checkpoint_from) % chart_save == 0) {
                const auto saved = Clock::now();
                for (int part : {0, 1})
                    if (charts[part].active)
                        charts[part].save(chart_file(part), chart_key(part, rad + 1));
                std::clog << "chart-only save at layer " << rad + 1 << " seconds "
                          << std::chrono::duration<double>(Clock::now() - saved).count() << '\n';
                // Test hook: end the process right after this save, as a crash would.
                const char *crash = std::getenv("IITM_TEST_EXIT_AFTER_SAVE");
                if (crash && std::stoi(crash) == rad + 1)
                    std::_Exit(3);
            }
        } else
#endif
        if (split) {
            advance(plus, first, first_chart);
            advance(minus, second, second_chart);
        } else
            advance(T, first, first_chart);
        if (checkpoint && !save_work) {
            if (split) {
                T = Matrix(n);
                expand(T, plus, first);
                expand(T, minus, second);
            }
            std::ofstream out(temp, std::ios::binary);
            out << key.str() << '\n' << rad + 1 << '\n';
            out.write(reinterpret_cast<const char *>(T.a.data()), T.a.size() * sizeof(Z));
            out.close();
            if (!out)
                throw std::runtime_error("checkpoint write failed");
            fs::rename(temp, file);
#ifdef WITH_CUDA
            // Every T checkpoint of the chart saves the chart too: the new T file makes older
            // chart files unusable, and a restart from the chart keeps the FP32 detail.
            if (chart_mode && rad + 1 < nr)
                for (int part : {0, 1})
                    if (charts[part].active)
                        charts[part].save(chart_file(part), chart_key(part, rad + 1));
            if (chart_mode && rad + 1 == nr)
                for (int part : {0, 1}) {
                    fs::remove(chart_file(part));
                    fs::remove(chart_file(part).string() + ".tmp"); // left by a crash during a save
                }
#endif
            if (has_work || native_packet)
                fs::remove(work_file);
            if (abandoned_temp)
                fs::remove(work_temp);
            if (split)
                std::vector<Z>().swap(T.a);
        }
        std::cout << id << " layer " << rad + 1 << "/" << nr << " seconds "
                  << std::chrono::duration<double>(Clock::now() - tic).count() << std::endl;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}

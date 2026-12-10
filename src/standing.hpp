// Lossless invariant imbedding in the real standing-wave basis.
// Included after material_rows(), since material assembly is shared with the
// outgoing-wave solver. All transposes below are ordinary transposes.
#include <limits>

#ifdef SCIPY_BLAS
#define dgemm_ scipy_dgemm_
#define dgetrf_ scipy_dgetrf_
#define dgetrs_ scipy_dgetrs_
#define dpstrf_ scipy_dpstrf_
#define dpotrf_ scipy_dpotrf_
#define dpotrs_ scipy_dpotrs_
#define dsyrk_ scipy_dsyrk_
#define dgemv_ scipy_dgemv_
#define dtrsm_ scipy_dtrsm_
#endif
extern "C" void dtrsm_(const char *, const char *, const char *, const char *, const int *, const int *,
                       const double *, double *, const int *, double *, const int *);
extern "C" void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
                       const double *, const int *, const double *, const int *, const double *, double *,
                       const int *);
extern "C" void dgetrf_(const int *, const int *, double *, const int *, int *, int *);
extern "C" void dgetrs_(const char *, const int *, const int *, const double *, const int *, const int *,
                         double *, const int *, int *);
extern "C" void dpstrf_(const char *, const int *, double *, const int *, int *, int *, const double *, double *, int *);
extern "C" void dpotrf_(const char *, const int *, double *, const int *, int *);
extern "C" void dpotrs_(const char *, const int *, const int *, const double *, const int *, double *, const int *, int *);
extern "C" void dsyrk_(const char *, const char *, const int *, const int *, const double *, const double *,
                       const int *, const double *, double *, const int *);
extern "C" void dgemv_(const char *, const int *, const int *, const double *, const double *, const int *,
                       const double *, const int *, const double *, double *, const int *);
struct RealArray {
    int rows = 0, cols = 0;
    std::vector<double> data;
    RealArray() = default;
    RealArray(int m, int n) : rows(m), cols(n), data(size_t(m) * n) {}
    double &operator()(int i, int j) { return data[size_t(j) * rows + i]; }
    double operator()(int i, int j) const { return data[size_t(j) * rows + i]; }
};
inline void real_product(const RealArray &a, const RealArray &b, RealArray &c, double beta = 0.) {
    if (!a.rows || !b.cols || !a.cols)
        return;
    const double one = 1.;
    dgemm_("N", "N", &a.rows, &b.cols, &a.cols, &one, a.data.data(), &a.rows, b.data.data(), &b.rows, &beta,
           c.data.data(), &c.rows);
}
// Restricted tangential and radial angular Gramians are positive semidefinite
// for a positive dielectric contrast. Use their pivoted Cholesky factors on
// thin outer shells. Pivot order is local to the factorization.
inline RealArray gram_factor(const RealArray &a) {
    const int n = a.rows;
    if (!n)
        return {};
    double diagonal = 0.;
    for (int i = 0; i < n; ++i)
        diagonal = std::max(diagonal, a(i, i));
    if (!(diagonal > 0.))
        return {};
    RealArray work = a;
    std::vector<int> piv(n);
    std::vector<double> scratch(2 * n);
    int rank = 0, info = 0;
    const double tolerance = diagonal * 1e-14;
    dpstrf_("L", &n, work.data.data(), &n, piv.data(), &rank, &tolerance, scratch.data(), &info);
    if (info != 1 || rank <= 0 || 2 * rank >= n)
        return {};
    RealArray factor(n, rank);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < rank; ++j)
        for (int i = j; i < n; ++i)
            factor(piv[i] - 1, j) = work(i, j);
    return factor;
}
inline void transpose_product(const RealArray &a, const RealArray &b, RealArray &c, double alpha = 1.,
                              double beta = 0.) {
    dgemm_("T", "N", &a.cols, &b.cols, &a.rows, &alpha, a.data.data(), &a.rows,
           b.data.data(), &b.rows, &beta, c.data.data(), &c.rows);
}
#include "grouped_material.hpp"

struct ReducedShell {
    RealArray tangential, radial, bridge, den;
    bool prepare(const RealArray &vt, const RealArray &vr, const std::vector<int> &electric,
                 const std::vector<double> &c) {
        tangential = gram_factor(vt);
        if (!tangential.cols)
            return false;
        radial = gram_factor(vr);
        if (!radial.cols)
            return false;
        // Write Vt=U U^t, Vr=V V^t and C=(diag(c) U_e)^t V.
        RealArray selected(vr.rows, tangential.cols);
        for (int j = 0; j < selected.cols; ++j)
            for (int i = 0; i < selected.rows; ++i)
                selected(i, j) = c[i] * tangential(electric[i], j);
        bridge = RealArray(tangential.cols, radial.cols);
        transpose_product(selected, radial, bridge);
        den = RealArray(radial.cols, radial.cols);
        transpose_product(bridge, bridge, den);
        for (int j = 0; j < den.rows; ++j)
            den(j, j) += 1.;
        int info = 0;
        dpotrf_("L", &den.rows, den.data.data(), &den.rows, &info);
        return info == 0;
    }
    void apply(const RealArray &ft, const RealArray &fr, RealArray &xt, RealArray &xr) const {
        RealArray y(tangential.cols, ft.cols), z(radial.cols, ft.cols);
        // Eliminate the radial feedback in the Gram basis:
        // z=(I+C^t C)^-1 (V^t fr-C^t U^t ft), xr=Vz, xt=U(U^t ft+Cz).
        transpose_product(tangential, ft, y);
        transpose_product(radial, fr, z);
        transpose_product(bridge, y, z, -1., 1.);
        int info = 0;
        dpotrs_("L", &den.rows, &z.cols, den.data.data(), &den.rows, z.data.data(), &z.rows, &info);
        if (info)
            throw std::runtime_error("reduced radial solve failed");
        real_product(bridge, z, y, 1.);
        real_product(tangential, y, xt);
        real_product(radial, z, xr);
    }
};
// Finite quadrature can give D - V both positive and negative eigenvalues.
struct SphereCorrection {
    RealArray factor;
    std::vector<int> sign;
    bool build(const RealArray &a, double sphere) {
        const int n = a.rows, limit = n / 4;
        if (!limit || !(sphere > 0.))
            return false;
        RealArray basis(n, limit);
        std::vector<double> diag(n), weights(limit);
        std::vector<int> signs;
        for (int i = 0; i < n; ++i)
            diag[i] = sphere - a(i, i);
        const double one = 1., minus = -1.;
        const int stride = 1;
        for (int j = 0; j < limit; ++j) {
            int p = 0;
            for (int i = 1; i < n; ++i)
                if (std::abs(diag[i]) > std::abs(diag[p]))
                    p = i;
            if (std::abs(diag[p]) <= sphere * 5e-14)
                break;
            double *col = &basis(0, j);
            for (int i = 0; i < n; ++i)
                col[i] = -a(i, p);
            col[p] += sphere;
            for (int i = 0; i < j; ++i)
                weights[i] = signs[i] * basis(p, i);
            if (j)
                dgemv_("N", &n, &j, &minus, basis.data.data(), &n, weights.data(), &stride,
                       &one, col, &stride);
            const double pivot = col[p];
            if (!std::isfinite(pivot) || std::abs(pivot) < sphere * 1e-16)
                return false;
            const int direction = pivot > 0. ? 1 : -1;
            signs.push_back(direction);
            const double inv = 1. / std::sqrt(std::abs(pivot));
            for (int i = 0; i < n; ++i) {
                col[i] *= inv;
                diag[i] -= direction * col[i] * col[i];
            }
            diag[p] = 0.;
        }
        const int rank = int(signs.size());
        if (!rank || rank == limit)
            return false;
        // Group columns by sign to verify the complete residual with two SYRKs.
        factor = RealArray(n, rank);
        sign.resize(rank);
        const int positive = std::count(signs.begin(), signs.end(), 1);
        int next_pos = 0, next_neg = positive;
        for (int j = 0; j < rank; ++j) {
            const int dst = signs[j] > 0 ? next_pos++ : next_neg++;
            sign[dst] = signs[j];
            std::copy_n(&basis(0, j), n, &factor(0, dst));
        }
        RealArray residual = a;
        for (int j = 0; j < n; ++j)
            residual(j, j) -= sphere;
        if (positive)
            dsyrk_("L", "N", &n, &positive, &one, factor.data.data(), &n, &one, residual.data.data(), &n);
        const int negative = rank - positive;
        if (negative)
            dsyrk_("L", "N", &n, &negative, &minus, &factor(0, positive), &n, &one, residual.data.data(), &n);
        double square = 0.;
#pragma omp parallel for reduction(+ : square) schedule(static)
        for (int j = 0; j < n; ++j) {
            square += residual(j, j) * residual(j, j);
            for (int i = j + 1; i < n; ++i)
                square += 2. * residual(i, j) * residual(i, j);
        }
        return square <= n * (sphere * 1e-10) * (sphere * 1e-10);
    }
};
// A nearly full material shell has V = D - W S W^t with diagonal signs S. D contains the
// analytic solid-sphere tangential and radial integrals; the columns of W
// describe the missing material. K couples the two components at electric
// modes via K_tr=c and K_rt=-c. The field satisfies x=V(f+Kx).
struct InnerShell {
    RealArray left, right, den;
    std::vector<int> piv;
    std::vector<double> inv;
    double dt = 0., dr = 0.;
    bool prepare(const RealArray &vt, const RealArray &vr, const std::vector<int> &electric,
                 const std::vector<double> &c, double tangent, double radial) {
        dt = tangent;
        dr = radial;
        SphereCorrection tangent_correction, radial_correction;
        if (!tangent_correction.build(vt, dt) || !radial_correction.build(vr, dr))
            return false;
        auto &u = tangent_correction.factor;
        auto &v = radial_correction.factor;
        const int n = vt.rows, q = vr.rows, k = u.cols + v.cols;
        if (4 * k > n + q)
            return false;
        RealArray w(n + q, k);
        for (int j = 0; j < u.cols; ++j)
            std::copy_n(&u(0, j), n, &w(0, j));
        for (int j = 0; j < v.cols; ++j)
            std::copy_n(&v(0, j), q, &w(n, u.cols + j));
        // P=(I-DK)^-1 acts independently on each pair of electric components.
        // left=P W, right=(I+DK)^-1 W, den=S+W^t K P W.
        left = w;
        right = w;
        RealArray coupling(n + q, k);
        inv.resize(q);
        for (int i = 0; i < q; ++i)
            inv[i] = 1. / (1. + dt * dr * c[i] * c[i]);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < k; ++j)
            for (int i = 0; i < q; ++i) {
                const int e = electric[i];
                const double t = w(e, j), r = w(n + i, j);
                left(e, j) = (t + dt * c[i] * r) * inv[i];
                left(n + i, j) = (r - dr * c[i] * t) * inv[i];
                right(e, j) = (t - dt * c[i] * r) * inv[i];
                right(n + i, j) = (r + dr * c[i] * t) * inv[i];
                coupling(e, j) = c[i] * left(n + i, j);
                coupling(n + i, j) = -c[i] * left(e, j);
            }
        den = RealArray(k, k);
        transpose_product(w, coupling, den);
        for (int j = 0; j < k; ++j)
            den(j, j) += j < u.cols ? tangent_correction.sign[j] : radial_correction.sign[j - u.cols];
        piv.resize(k);
        int info = 0;
        dgetrf_(&k, &k, den.data.data(), &k, piv.data(), &info);
        return info == 0;
    }
    void apply(const RealArray &ft, const RealArray &fr, RealArray &xt, RealArray &xr,
               const std::vector<int> &electric, const std::vector<double> &c) const {
        const int n = ft.rows, q = fr.rows, columns = ft.cols;
        RealArray field(n + q, columns), y(den.rows, columns);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < columns; ++j) {
            std::copy_n(ft.data.data() + size_t(j) * n, n, &field(0, j));
            std::copy_n(fr.data.data() + size_t(j) * q, q, &field(n, j));
        }
        transpose_product(right, field, y, -1.);
        int info = 0;
        dgetrs_("N", &den.rows, &columns, den.data.data(), &den.rows, piv.data(), y.data.data(), &y.rows, &info);
        if (info)
            throw std::runtime_error("inner shell solve failed");
#pragma omp parallel for schedule(static)
        for (int j = 0; j < columns; ++j) {
            for (int i = 0; i < n; ++i)
                field(i, j) = dt * ft(i, j);
            for (int i = 0; i < q; ++i) {
                const int e = electric[i];
                field(e, j) = dt * (ft(e, j) + c[i] * dr * fr(i, j)) * inv[i];
                field(n + i, j) = dr * (fr(i, j) - c[i] * dt * ft(e, j)) * inv[i];
            }
        }
        real_product(left, y, field, 1.);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < columns; ++j) {
            std::copy_n(&field(0, j), n, &xt(0, j));
            std::copy_n(&field(n, j), q, &xr(0, j));
        }
    }
};
struct StandingBlock {
    RealArray regular, irregular;
    std::vector<double> scale;
    int marched = 0;
    double column_spread = 1.;
    // Move the power-of-two mode scaling to the current radius. Exact in FP64.
    void rebalance(const std::vector<Wave> &waves) {
        const int n = regular.rows;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            const double fresh =
                std::ldexp(1., std::ilogb(std::max({1., std::abs(waves[i].h[0]), std::abs(waves[i].h[1])})));
            if (fresh == scale[i])
                continue;
            const double ratio = scale[i] / fresh;
            for (int j = 0; j < regular.cols; ++j) {
                regular(i, j) *= ratio;
                irregular(i, j) /= ratio;
            }
            scale[i] = fresh;
        }
    }
    // Right-multiply the real chart so that regular + i irregular/scale^2 is unitary.
    // Any invertible column transformation leaves the T-matrix unchanged.
    double orthonormalize() {
        const int n = regular.rows, cols = regular.cols;
        RealArray gram(cols, cols), weighted(n, cols);
        static const bool balanced = std::getenv("IITM_CHART_METRIC") &&
                                     std::string(std::getenv("IITM_CHART_METRIC")) == "balanced";
#pragma omp parallel for schedule(static)
        for (int j = 0; j < cols; ++j)
            for (int i = 0; i < n; ++i)
                weighted(i, j) = balanced ? irregular(i, j) : (irregular(i, j) / scale[i]) / scale[i];
        // Power-of-two column normalization is exact and removes the growth of
        // evanescent incident columns before the Gram matrix is formed.
        double norm_low = 1e300, norm_high = 0.;
#pragma omp parallel for schedule(static) reduction(min : norm_low) reduction(max : norm_high)
        for (int j = 0; j < cols; ++j) {
            double square = 0.;
            for (int i = 0; i < n; ++i)
                square += regular(i, j) * regular(i, j) + weighted(i, j) * weighted(i, j);
            norm_low = std::min(norm_low, square);
            norm_high = std::max(norm_high, square);
            const double factor = std::ldexp(1., -std::ilogb(std::sqrt(square)));
            for (int i = 0; i < n; ++i) {
                regular(i, j) *= factor;
                irregular(i, j) *= factor;
                weighted(i, j) *= factor;
            }
        }
        column_spread = std::sqrt(norm_high / norm_low);
        const double one = 1., zero = 0.;
        dsyrk_("U", "T", &cols, &n, &one, regular.data.data(), &n, &zero, gram.data.data(), &cols);
        dsyrk_("U", "T", &cols, &n, &one, weighted.data.data(), &n, &one, gram.data.data(), &cols);
        int info = 0;
        dpotrf_("U", &cols, gram.data.data(), &cols, &info);
        if (info)
            throw std::runtime_error("chart Gram factorization failed");
        double low = gram(0, 0), high = gram(0, 0);
        for (int j = 1; j < cols; ++j) {
            low = std::min(low, gram(j, j));
            high = std::max(high, gram(j, j));
        }
        dtrsm_("R", "U", "N", "N", &n, &cols, &one, gram.data.data(), &cols, regular.data.data(), &n);
        dtrsm_("R", "U", "N", "N", &n, &cols, &one, gram.data.data(), &cols, irregular.data.data(), &n);
        return high / low;
    }
    static Z phase(int pol) { return pol ? Z(0, 1) : Z(1, 0); }
    void start(const Matrix &t, const Basis &b, const std::vector<Wave> &waves) {
        int n = t.n;
        // A mixed-precision checkpoint can have a small lossless-unitarity
        // defect. A one-phase real basis would discard part of its field,
        // amplified near a standing-wave pole. Check each incoming column.
        double defect = 0.;
#pragma omp parallel for reduction(max : defect) schedule(static)
        for (int j = 0; j < n; ++j) {
            double power = 0.;
            for (int i = 0; i < n; ++i)
                power += std::norm(t(i, j));
            defect = std::max(defect, std::abs(power + t(j, j).real()) / (1. + power));
        }
        const char *check = std::getenv("IITM_CHECK_REAL_CHART");
        bool complex_basis = defect > 2e-12;
        double tangent = .375;
        if (std::getenv("IITM_COMPLEX_STANDING")) {
            complex_basis = true;
        } else if (complex_basis && defect <= 1e-9 && n <= 4096 && check && std::string(check) == "1") {
            // Use a different standing-wave phase near the precision boundary.
            // Accept it only after reconstructing the complete incoming field.
            tangent = -.375;
            initialize(t, b, waves, false, tangent);
            const double error = reconstruction_error(t, b);
            complex_basis = !(error <= 1e-9);
            std::clog << "balanced chart defect " << defect << " reconstruction " << error
                      << " columns " << (complex_basis ? 2 * n : n) << '\n';
        }
        initialize(t, b, waves, complex_basis, tangent);
    }
    // Consumes the trial chart in the same normalization as an ordinary checkpoint.
    double reconstruction_error(const Matrix &t, const Basis &b) {
        const int n = t.n;
        const auto trial_scale = scale;
        Matrix recovered(0);
        recovered.n = n;
        try {
            finish(recovered, b);
        } catch (const std::runtime_error &) {
            // A singular coordinate system still admits the two-panel representation.
            return std::numeric_limits<double>::infinity();
        }

        double total = 0., diff = 0., worst = 0.;
        double near_total = 0., near_diff = 0., near_worst = 0.;
#pragma omp parallel for reduction(+ : total, diff, near_total, near_diff) reduction(max : worst, near_worst) schedule(static)
        for (int j = 0; j < n; ++j) {
            double power = 0., delta = 0., near_power = 0., near_delta = 0.;
            for (int i = 0; i < n; ++i) {
                const Z field = t(i, j), change = field - recovered(i, j);
                power += std::norm(field);
                delta += std::norm(change);
                // The irregular-wave coefficients have scale factors on both indices.
                near_power += std::norm((field * trial_scale[i]) * trial_scale[j]);
                near_delta += std::norm((change * trial_scale[i]) * trial_scale[j]);
            }
            total += power;
            diff += delta;
            near_total += near_power;
            near_diff += near_delta;
            worst = std::max(worst, delta / (1. + power));
            near_worst = std::max(near_worst, near_delta / (1. + near_power));
        }
        if (!(total > 0. && near_total > 0. && std::isfinite(total) && std::isfinite(diff) &&
              std::isfinite(near_total) && std::isfinite(near_diff)))
            return std::numeric_limits<double>::infinity();
        return std::sqrt(std::max({diff / total, worst, near_diff / near_total, near_worst}));
    }
    void initialize(const Matrix &t, const Basis &b, const std::vector<Wave> &waves,
                    bool complex_basis, double tangent) {
        const int n = t.n;
        scale.resize(n);
        const int columns = complex_basis ? 2 * n : n;
        regular = RealArray(n, columns);
        irregular = RealArray(n, columns);
        for (int i = 0; i < n; i++)
            scale[i] =
                std::ldexp(1., std::ilogb(std::max({1., std::abs(waves[i].h[0]), std::abs(waves[i].h[1])})));
        // A common complex phase chooses a real basis of regular solutions.
        // Left/right power-of-two scaling balances the evanescent modes.
        const Z chart(1., tangent);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++) {
                Z z = std::conj(phase(b.ms[i].pol)) * t(i, j) * phase(b.ms[j].pol);
                if (complex_basis) {
                    // A=I+T, B=iT gives A+iB=I for any incoming matrix.
                    // Store the two real RHS panels side by side for real BLAS.
                    regular(i, j) = double(i == j) + (z.real() / scale[i]) * scale[j];
                    regular(i, n + j) = (z.imag() / scale[i]) * scale[j];
                    irregular(i, j) = (-z.imag() * scale[i]) * scale[j];
                    irregular(i, n + j) = (z.real() * scale[i]) * scale[j];
                } else {
                    z *= chart;
                    regular(i, j) = double(i == j) + (z.real() / scale[i]) * scale[j];
                    irregular(i, j) = (-z.imag() * scale[i]) * scale[j];
                }
            }
    }
    void finish(Matrix &t, const Basis &b) {
        if (scale.empty())
            return;
        int n = t.n;
        Matrix den(n), rhs(n);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++) {
                const Z a(regular(i, j), regular.cols == n ? 0. : regular(i, n + j));
                const Z bcoef(irregular(i, j), irregular.cols == n ? 0. : irregular(i, n + j));
                const Z ib(-bcoef.imag(), bcoef.real());
                den(j, i) = a + (ib / scale[i]) / scale[i];
                rhs(j, i) = -ib;
            }
        regular = RealArray();
        irregular = RealArray();
        solve(den, rhs, false);
        t.a.resize(size_t(n) * n);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++)
                t(i, j) =
                    (phase(b.ms[i].pol) * rhs(j, i) * std::conj(phase(b.ms[j].pol)) / scale[i]) / scale[j];
        scale.clear();
    }
    void advance(Matrix &t, const Basis &b, const Geometry &g, const Grid &theta, const Angular &a,
                 int L, double r, double dr) {
        const auto &ms = b.ms;
        int n = t.n;
        auto waves = modal_waves(ms, r);
        std::vector<double> norm(n);
        std::vector<int> electric, position(n, -1);
        for (int i = 0; i < n; i++) {
            int l = ms[i].l;
            norm[i] = std::sqrt((2. * l + 1) / (2. * l * (l + 1)));
            if (ms[i].pol) {
                position[i] = electric.size();
                electric.push_back(i);
            }
        }
        if (scale.empty()) {
            start(t, b, waves);
            std::vector<Z>().swap(t.a);
            marched = 0;
        }
        // A long stretch without a checkpoint lets the real chart become ill
        // conditioned (2.7e-2 off the FP64 path after 128 of 192 layers at L=85).
        // Re-orthonormalize it every 32 layers after the last start; a checkpoint
        // restarts the count, so the shipped intervals (8 to 32 layers) never pay for it.
        // IITM_ORTHO_EVERY=0 turns it off.
        static const int ortho_every = std::getenv("IITM_ORTHO_EVERY") ? std::stoi(std::getenv("IITM_ORTHO_EVERY")) : 32;
        if (ortho_every > 0 && regular.cols == n && marched > 0 && marched % ortho_every == 0) {
            rebalance(waves);
            const double spread = orthonormalize();
            if (std::getenv("IITM_ORTHO_LOG"))
                std::clog << "chart layer " << marched << " factor spread " << spread << " columns " << column_spread << '\n';
        }
        ++marched;
        int q = electric.size();
        auto f = fourier(g, r, theta, L);
        RealArray vt(n, n), vr(q, q);
        const char *assembly = std::getenv("IITM_MATERIAL_ASSEMBLY");
        const std::string mode = assembly ? assembly : "auto";
        if (mode != "auto" && mode != "pairs" && mode != "blas")
            throw std::invalid_argument("IITM_MATERIAL_ASSEMBLY expects auto, pairs or blas");
        if (mode == "blas" || (mode == "auto" && n >= 3000 && a.half >= 48)) {
            grouped_material(b, a, f, norm, position, g, r, dr, vt, vr);
        } else {
            material_rows(
                b, a, f, norm, g, r, dr, 0, n,
                [&](int i, int j, Z tangential, Z radial) {
                    double v =
                        ms[i].pol == ms[j].pol ? tangential.real() : ((ms[i].pol ? 1. : -1.) * tangential.imag());
                    vt(i, j) = vt(j, i) = v;
                    if (ms[i].pol && ms[j].pol)
                        vr(position[i], position[j]) = vr(position[j], position[i]) = radial.real();
                },
                true);
        }
        std::vector<double> c(q);
        for (int a = 0; a < q; a++) {
            const auto &w = waves[electric[a]];
            c[a] = .5 * (w.j[0] * w.h[1].imag() - w.h[0].imag() * w.j[1]);
        }
        ReducedShell reduced;
        double coverage = 0.;
        for (int t = 0; t < a.half; ++t)
            coverage += f[t];
        coverage *= 3 / M_PI;
        // coverage is the fraction of the spherical surface inside the prism.
        // A thin shell has low-rank tangential and radial Gramians even when
        // the complete sector has tens of thousands of modes. The bounded
        // near-sphere correction and the outer Gram factors have different costs.
        const bool can_reduce = g.index > 1. && n >= 96 && !std::getenv("IITM_DENSE_SHELLS");
        const double outer_limit = n <= 4096 ? .22 : .1;
        const bool compressed = can_reduce && coverage < outer_limit &&
                                reduced.prepare(vt, vr, electric, c);
        InnerShell inner;
        const double full = dr * r * r * (g.index * g.index - 1.);
        const bool near_sphere = can_reduce && n <= 4096 && coverage > .94 &&
                                 inner.prepare(vt, vr, electric, c, full, full / (g.index * g.index));
        // For many incident columns, solve once for the radial response
        // (I + Vr C Vt_ee C)^-1 Vr, then apply it to each RHS with GEMM.
        const bool factor_response = q >= 96 && regular.cols >= q + q/2;
        RealArray den, coupling;
        std::vector<int> piv(q);
        if (compressed || near_sphere) {
            vt = RealArray();
            vr = RealArray();
        } else if (q) {
            reduced = ReducedShell();
            den = RealArray(q, q);
            coupling = RealArray(n, q);
            RealArray cnn(q, q);
#pragma omp parallel for schedule(static)
            for (int j = 0; j < q; j++) {
                for (int i = 0; i < n; i++)
                    coupling(i, j) = vt(i, electric[j]) * c[j];
                for (int i = 0; i < q; i++)
                    cnn(i, j) = c[i] * coupling(electric[i], j);
            }
            real_product(vr, cnn, den);
            for (int i = 0; i < q; i++)
                den(i, i) += 1;
            int info = 0;
            dgetrf_(&q, &q, den.data.data(), &q, piv.data(), &info);
            if (info)
                throw std::runtime_error("standing radial factorization failed");
            if (factor_response) {
                dgetrs_("N", &q, &q, den.data.data(), &q, piv.data(), vr.data.data(), &q, &info);
                if (info)
                    throw std::runtime_error("standing radial response solve failed");
                den = RealArray();
            }
        }
        // Reuse balanced radial wave factors for every incident column.
        // Keep mode coefficients contiguous for the per-column streaming loops.
        std::vector<double> jt(n), yt(n), jr(q), yr(q);
        for (int i = 0; i < n; ++i) {
            jt[i] = waves[i].j[0] * scale[i];
            yt[i] = waves[i].h[0].imag() / scale[i];
            if (position[i] >= 0) {
                jr[position[i]] = waves[i].j[1] * scale[i];
                yr[position[i]] = waves[i].h[1].imag() / scale[i];
            }
        }
        // Independent incident columns share the same shell and radial factors.
        const char *setting = std::getenv("IITM_RHS_TILE");
        const int tile = setting ? std::stoi(setting) : (n >= 1536 ? 512 : regular.cols);
        if (tile < 1)
            throw std::invalid_argument("IITM_RHS_TILE must be positive");
        for (int first = 0; first < regular.cols; ) {
            int columns = std::min(tile, regular.cols - first);
            RealArray ft(n, columns), fr(q, columns), xt(n, columns), xr(q, columns);
#pragma omp parallel for schedule(static)
            for (int j = 0; j < columns; ++j) {
                const double *reg = &regular(0, first+j), *irr = &irregular(0, first+j);
#pragma omp simd
                for (int i = 0; i < n; ++i)
                    ft(i,j) = jt[i]*reg[i] + yt[i]*irr[i];
                for (int a = 0; a < q; ++a)
                    fr(a,j) = jr[a]*reg[electric[a]] + yr[a]*irr[electric[a]];
            }
            if (compressed)
                reduced.apply(ft, fr, xt, xr);
            else if (near_sphere)
                inner.apply(ft, fr, xt, xr, electric, c);
            else
                real_product(vt, ft, xt);
            if (q && !compressed && !near_sphere) {
#pragma omp parallel for schedule(static)
                for (int j = 0; j < columns; j++)
                    for (int i = 0; i < q; i++)
                        fr(i, j) -= c[i] * xt(electric[i], j);
                real_product(vr, fr, xr);
                if (!factor_response) {
                    int info = 0;
                    dgetrs_("N", &q, &columns, den.data.data(), &q, piv.data(), xr.data.data(), &q, &info);
                    if (info)
                        throw std::runtime_error("standing radial solve failed");
                }
                real_product(coupling, xr, xt, 1.);
            }
#pragma omp parallel for schedule(static)
            for (int j = 0; j < columns; j++)
                for (int i = 0; i < n; i++) {
                    const int a = position[i];
                    const double x = xt(i,j);
                    double da = yt[i]*x, db = jt[i]*x;
                    if (a >= 0) {
                        da += yr[a]*xr(a,j);
                        db += jr[a]*xr(a,j);
                    }
                    regular(i,first+j) += da;
                    irregular(i,first+j) -= db;
                }
            first += columns;
        }
    }
};

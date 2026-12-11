#pragma once
#include <vector>
// Lossless layers in a real standing-wave chart that stays on the device.
// The chart holds N real solutions as coefficients of regular and irregular
// waves. A layer costs real FP32 matrix products; every few layers (adapted to
// the measured condition number) the chart is re-orthonormalized. Any invertible
// change of the columns leaves the T-matrix unchanged.
// Rows use the device ordering: electric modes first, then magnetic modes.
struct ChartMode {
    int m, pol;        // azimuthal index and wave type
    int index, mirror; // rows of the mode and of its mirror image in the angular tables
    int shift;         // binary exponent of old row scale / new row scale
    float jt, yt;      // balanced tangential regular and irregular radial factors
    float jr, yr;      // the same for the radial component of electric modes
    float c;           // coupling between tangential and radial components
    double norm;       // angular normalization (FP64: the same in every layer)
    double momentum;   // sqrt(l(l+1))
    float weight;      // 1/scale^2 of the row: T conversion and the unitary Gram metric
};
struct ChartLayer {
    int eigen;                   // 0, or the vertical-mirror eigenvalue of the basis
    int nodes;                   // polar nodes on the half sphere
    int begin, end;              // nodes where the azimuthal harmonics are nonzero
    double material, inv_eps;    // dr r^2 (eps-1) 6/pi and 1/eps
    bool new_weights;            // upload the Fourier weights of this layer
    bool orthonormalize;         // re-orthonormalize before the layer
};
// part selects one of two charts (the two mirror eigenbases of sectors 0 and 3).
void cuda_chart_upload(int part, int n, int q, const std::vector<float> &regular,
                       const std::vector<float> &irregular, const std::vector<int> &same_m_pairs);
// Returns the ratio of the largest to the smallest Cholesky pivot when the
// layer re-orthonormalized the chart, otherwise 0.
double cuda_chart_layer(int part, const std::vector<ChartMode> &modes, const ChartLayer &layer,
                        const std::vector<double> &fourier);
// Orthonormalizes and copies the chart to the host. The device copy stays valid.
double cuda_chart_download(int part, const std::vector<ChartMode> &modes, std::vector<float> &regular,
                           std::vector<float> &irregular);
// T-matrix of the chart in device row order, Y = -i B (A + i B/scale^2)^-1,
// with A, B the balanced regular and irregular coefficients. Returned
// transposed and in FP32: y[e + n d] = Y(d, e). The device chart stays valid.
// fp64 solves in complex FP64 on the device (same FP32 chart): the complex FP32 LU is
// about 9e-5 off at ka = 200, L = 200, the FP64 solve 1.4e-5, at about 6x its time.
double cuda_chart_matrix(int part, const std::vector<ChartMode> &modes, std::vector<float> &y, bool fp64 = false);
void cuda_chart_release();

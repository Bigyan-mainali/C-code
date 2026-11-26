// ekhi_es.cpp -- Electrostatic electron Kelvin-Helmholtz instability (ES EKHI)
// in a finite-width shear layer, compressible electron-fluid model.
//
//   U0(z) = U0 tanh(z/d),   n0(z) = nbar [1 + eps tanh(z/d)],   P0 = const
//
// Dimensionless units: lengths / lambda_bar, times / omega_pe_bar,
// speeds / c_s_bar (lambda_bar = c_s_bar / omega_pe_bar, as in Che 2024).
//
// Linear system (see es_ekhi_tanh.pdf, Eq. 7.2), Y = (xi, P, phi, psi):
//   xi'  = -(1 - k^2/(N Om^2)) P - (k^2/Om^2) phi
//   P'   =  N Om^2 xi + N psi
//   phi' =  psi
//   psi' = -N' xi + N P + k^2 phi,            Om = w - kx U(z)
//
// Dispersion relation D(w) = det[Y1+(0) Y2+(0) Y1-(0) Y2-(0)] = 0, computed with
// the compound-matrix method (2-forms Y1^Y2 in C^6). D is analytic for Im w > 0,
// so the argument principle counts all unstable roots inside a rectangle.
//
// Standard C++17 only; no external libraries.
//   build:  g++ -O2 -std=c++17 -o ekhi_es ekhi_es.cpp
//   usage:  ./ekhi_es test
//           ./ekhi_es roots      k U0 d eps            (all unstable roots, kx = k)
//           ./ekhi_es scan       d dU eps kmin kmax nk  (most unstable root vs k)
//           ./ekhi_es scanall    d dU eps kmin kmax nk  (every unstable root vs k)
//           ./ekhi_es transition dU eps dmin dmax nd nk (max growth vs layer width)
//           ./ekhi_es step       k U0 eps               (step-limit roots, d -> 0)

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using cd = std::complex<double>;
static const cd I(0.0, 1.0);
static const double PI = 3.14159265358979323846;

struct Par {
    double k;    // |k| lambda_bar
    double kx;   // k_x lambda_bar (kx = k for 2D modes)
    double U0;   // U0 / c_s_bar   (Delta U = 2 U0)
    double d;    // d / lambda_bar
    double eps;  // density contrast
};

// ------------------------------------------------------------------ matrix M(z)
static void Mmat(double z, cd w, const Par& p, cd A[4][4]) {
    double t = std::tanh(z / p.d);
    double N = 1.0 + p.eps * t;
    double Np = p.eps / p.d * (1.0 - t * t);
    cd Om = w - p.kx * p.U0 * t;
    cd Om2 = Om * Om;
    double k2 = p.k * p.k;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) A[i][j] = 0.0;
    A[0][1] = -(1.0 - k2 / (N * Om2));
    A[0][2] = -k2 / Om2;
    A[1][0] = N * Om2;
    A[1][3] = N;
    A[2][3] = 1.0;
    A[3][0] = -Np;
    A[3][1] = N;
    A[3][2] = k2;
}

// --------------------------------------------------- second compound matrix
// pair index r <-> (i,j), i<j : 0:(0,1) 1:(0,2) 2:(0,3) 3:(1,2) 4:(1,3) 5:(2,3)
static const int PR[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
static int pidx(int a, int b) {  // a < b
    static const int T[4][4] = {{-1, 0, 1, 2}, {-1, -1, 3, 4}, {-1, -1, -1, 5}, {-1, -1, -1, -1}};
    return T[a][b];
}
static void addc(cd C[6][6], int r, int a, int b, cd coef) {
    if (a == b || coef == 0.0) return;
    double s = 1.0;
    if (a > b) { std::swap(a, b); s = -1.0; }
    C[r][pidx(a, b)] += s * coef;
}
// y_ij = Y1_i Y2_j - Y1_j Y2_i ;  y_ij' = sum_m A_im y_mj + A_jm y_im
static void compound(const cd A[4][4], cd C[6][6]) {
    for (int r = 0; r < 6; ++r)
        for (int s = 0; s < 6; ++s) C[r][s] = 0.0;
    for (int r = 0; r < 6; ++r) {
        int i = PR[r][0], j = PR[r][1];
        for (int m = 0; m < 4; ++m) {
            addc(C, r, m, j, A[i][m]);
            addc(C, r, i, m, A[j][m]);
        }
    }
}
static void wedge(const cd a[4], const cd b[4], cd y[6]) {
    for (int r = 0; r < 6; ++r) {
        int i = PR[r][0], j = PR[r][1];
        y[r] = a[i] * b[j] - a[j] * b[i];
    }
}

// ------------------------------------------- asymptotic decaying eigenvectors
// side = +1: z -> +inf (Lambda = -k, -kappa+) ; side = -1: z -> -inf (+k, +kappa-)
static void asym(cd w, const Par& p, int side, cd& l1, cd v1[4], cd& l2, cd v2[4]) {
    double N = 1.0 + side * p.eps;
    cd Om = w - double(side) * p.kx * p.U0;
    cd Om2 = Om * Om;
    cd kap = std::sqrt(p.k * p.k + N * N - N * Om2);  // principal branch: Re >= 0
    cd g = 1.0 / (N - Om2);
    l1 = -double(side) * p.k;  // Laplace / potential branch
    v1[0] = -l1 / Om2; v1[1] = 0.0; v1[2] = 1.0; v1[3] = l1;
    l2 = -double(side) * kap;  // acoustic-Langmuir branch
    v2[0] = -l2 * g / N; v2[1] = 1.0; v2[2] = g; v2[3] = l2 * g;
}

// --------------------------------------- Dormand-Prince 5(4) adaptive integrator
// integrates y' = (C(z) - lam I) y from z0 to z1 (6 complex components)
static int g_nfev = 0;
static void rhs(double z, const cd y[6], cd dy[6], cd w, const Par& p, cd lam) {
    cd A[4][4], C[6][6];
    Mmat(z, w, p, A);
    compound(A, C);
    for (int r = 0; r < 6; ++r) {
        cd s = -lam * y[r];
        for (int c = 0; c < 6; ++c) s += C[r][c] * y[c];
        dy[r] = s;
    }
    ++g_nfev;
}

static bool integrate(cd y[6], double z0, double z1, cd w, const Par& p, cd lam,
                      double rtol = 1e-9) {
    static const double c2 = 1. / 5, c3 = 3. / 10, c4 = 4. / 5, c5 = 8. / 9;
    static const double a21 = 1. / 5;
    static const double a31 = 3. / 40, a32 = 9. / 40;
    static const double a41 = 44. / 45, a42 = -56. / 15, a43 = 32. / 9;
    static const double a51 = 19372. / 6561, a52 = -25360. / 2187, a53 = 64448. / 6561,
                        a54 = -212. / 729;
    static const double a61 = 9017. / 3168, a62 = -355. / 33, a63 = 46732. / 5247,
                        a64 = 49. / 176, a65 = -5103. / 18656;
    static const double b1 = 35. / 384, b3 = 500. / 1113, b4 = 125. / 192,
                        b5 = -2187. / 6784, b6 = 11. / 84;
    static const double e1 = 71. / 57600, e3 = -71. / 16695, e4 = 71. / 1920,
                        e5 = -17253. / 339200, e6 = 22. / 525, e7 = -1. / 40;
    double dir = (z1 > z0) ? 1.0 : -1.0;
    double span = std::fabs(z1 - z0);
    double h = dir * std::min(0.01 * span, 0.05 * p.d);
    double z = z0;
    cd k1[6], k2[6], k3[6], k4[6], k5[6], k6[6], k7[6], yt[6], yn[6];
    rhs(z, y, k1, w, p, lam);
    int steps = 0;
    while (dir * (z1 - z) > 1e-14 * span) {
        if (dir * (z + h - z1) > 0) h = z1 - z;
        for (int i = 0; i < 6; ++i) yt[i] = y[i] + h * (a21 * k1[i]);
        rhs(z + c2 * h, yt, k2, w, p, lam);
        for (int i = 0; i < 6; ++i) yt[i] = y[i] + h * (a31 * k1[i] + a32 * k2[i]);
        rhs(z + c3 * h, yt, k3, w, p, lam);
        for (int i = 0; i < 6; ++i) yt[i] = y[i] + h * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]);
        rhs(z + c4 * h, yt, k4, w, p, lam);
        for (int i = 0; i < 6; ++i)
            yt[i] = y[i] + h * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]);
        rhs(z + c5 * h, yt, k5, w, p, lam);
        for (int i = 0; i < 6; ++i)
            yt[i] = y[i] + h * (a61 * k1[i] + a62 * k2[i] + a63 * k3[i] + a64 * k4[i] + a65 * k5[i]);
        rhs(z + h, yt, k6, w, p, lam);
        for (int i = 0; i < 6; ++i)
            yn[i] = y[i] + h * (b1 * k1[i] + b3 * k3[i] + b4 * k4[i] + b5 * k5[i] + b6 * k6[i]);
        rhs(z + h, yn, k7, w, p, lam);
        double ynorm = 0.0, enorm = 0.0;
        for (int i = 0; i < 6; ++i) ynorm = std::max(ynorm, std::max(std::abs(y[i]), std::abs(yn[i])));
        for (int i = 0; i < 6; ++i) {
            cd e = h * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] + e7 * k7[i]);
            enorm = std::max(enorm, std::abs(e));
        }
        double err = enorm / (rtol * ynorm + 1e-300);
        if (err <= 1.0) {
            z += h;
            for (int i = 0; i < 6; ++i) { y[i] = yn[i]; k1[i] = k7[i]; }  // FSAL
        }
        double fac = (err == 0.0) ? 5.0 : 0.9 * std::pow(err, -0.2);
        h *= std::min(5.0, std::max(0.2, fac));
        if (++steps > 2000000 || std::fabs(h) < 1e-14 * span) return false;
    }
    return true;
}

// ------------------------------------------------------- dispersion function
// Profiles are saturated to 1 - tanh(L/d) ~ 2e-13 at L = 15 d, and the integration
// starts on the exact asymptotic eigenvectors, so L = 15 d suffices and is
// independent of w (D stays analytic in w).
static cd Dtanh(cd w, const Par& p, double rtol = 1e-9) {
    double L = 15.0 * p.d;
    cd y[2][6];
    for (int s = 0; s < 2; ++s) {
        int side = (s == 0) ? +1 : -1;
        cd l1, l2, v1[4], v2[4];
        asym(w, p, side, l1, v1, l2, v2);
        wedge(v1, v2, y[s]);
        integrate(y[s], side * L, 0.0, w, p, l1 + l2, rtol);
    }
    const cd* a = y[0];
    const cd* b = y[1];
    return a[0] * b[5] - a[1] * b[4] + a[2] * b[3] + a[3] * b[2] - a[4] * b[1] + a[5] * b[0];
}

// --------------------------------------------- exact step limit (d -> 0), Eq. 9.4
static cd Dstep(cd w, const Par& p) {
    double N1 = 1 + p.eps, N2 = 1 - p.eps, k = p.k;
    cd O1 = w - p.kx * p.U0, O2 = w + p.kx * p.U0;
    cd k1 = std::sqrt(k * k + N1 * N1 - N1 * O1 * O1);
    cd k2 = std::sqrt(k * k + N2 * N2 - N2 * O2 * O2);
    cd g1 = 1.0 / (N1 - O1 * O1), g2 = 1.0 / (N2 - O2 * O2);
    cd m[3][3] = {
        {g1 - g2, 1.0, -1.0},
        {-k1 * g1 - k2 * g2 + (N1 - N2) * k1 * g1 / N1, -k + (N1 - N2) * k / (O1 * O1), -k},
        {k1 * g1 / N1 + k2 * g2 / N2, k / (O1 * O1), k / (O2 * O2)}};
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
           m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
           m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

// ------------------------------------------------------------- root finders
using CFun = std::function<cd(cd)>;

static bool secant(const CFun& f, cd w0, cd w1, cd& root, double tol = 1e-10, int itmax = 60) {
    cd f0 = f(w0), f1 = f(w1);
    for (int it = 0; it < itmax; ++it) {
        if (f1 == f0) break;
        cd w2 = w1 - f1 * (w1 - w0) / (f1 - f0);
        if (!std::isfinite(w2.real()) || !std::isfinite(w2.imag())) return false;
        if (std::abs(w2 - w1) < tol * std::max(1.0, std::abs(w2))) { root = w2; return true; }
        w0 = w1; f0 = f1; w1 = w2; f1 = f(w2);
    }
    return false;
}

// change of arg f along segment a->b, adaptive bisection
// Contour integrals of d(log f) along a segment, with adaptive bisection.
// Refines on phase AND modulus: near a pole/zero just outside the contour the
// phase can wrap by 2*pi between two samples while |f| changes sharply.
//   acc.dlog   += sum Delta log f              -> 2*pi*i * (#zeros - #poles)
//   acc.moment += sum z_mid * Delta log f      -> 2*pi*i * (sum of zeros)
struct LogAcc { cd dlog = 0.0, moment = 0.0; };

static void logSeg(const CFun& f, cd a, cd b, cd fa, cd fb, int depth, LogAcc& acc) {
    // look-ahead: accept [a,b] only if the whole segment AND both halves are smooth.
    // (Two samples placed symmetrically about a near-axis double pole have equal
    //  phase and modulus although the phase wraps by 2*pi in between.)
    cd m = 0.5 * (a + b);
    cd fm = f(m);
    auto smooth = [](cd r) {
        return std::fabs(std::arg(r)) < 0.3 && std::fabs(std::log(std::abs(r))) < 0.3;
    };
    if ((smooth(fb / fa) && smooth(fm / fa) && smooth(fb / fm)) || depth > 30) {
        cd d1(std::log(std::abs(fm / fa)), std::arg(fm / fa));
        cd d2(std::log(std::abs(fb / fm)), std::arg(fb / fm));
        acc.dlog += d1 + d2;
        acc.moment += 0.5 * (a + m) * d1 + 0.5 * (m + b) * d2;
        return;
    }
    logSeg(f, a, m, fa, fm, depth + 1, acc);
    logSeg(f, m, b, fm, fb, depth + 1, acc);
}

struct Rect { double x0, x1, y0, y1; };

static LogAcc contour(const CFun& f, const Rect& R, int nper = 12) {
    cd c[5] = {cd(R.x0, R.y0), cd(R.x1, R.y0), cd(R.x1, R.y1), cd(R.x0, R.y1), cd(R.x0, R.y0)};
    LogAcc acc;
    for (int e = 0; e < 4; ++e) {
        cd a = c[e], b = c[e + 1];
        cd prev = a, fprev = f(a);
        for (int s = 1; s <= nper; ++s) {
            cd q = a + (b - a) * (double(s) / nper);
            cd fq = f(q);
            logSeg(f, prev, q, fprev, fq, 0, acc);
            prev = q; fprev = fq;
        }
    }
    return acc;
}

static int windingCount(const CFun& f, const Rect& R) {
    return int(std::lround(contour(f, R).dlog.imag() / (2 * PI)));
}

static void addRoot(std::vector<cd>& roots, cd r) {
    for (auto& q : roots)
        if (std::abs(q - r) < 1e-6 * std::max(1.0, std::abs(r))) return;
    roots.push_back(r);
}

static void locate(const CFun& f, const Rect& R, int n, std::vector<cd>& roots, int depth = 0) {
    if (n <= 0) return;
    double wx = R.x1 - R.x0, wy = R.y1 - R.y0;
    if (n == 1) {
        // isolated root: first moment of the contour integral gives its location
        LogAcc acc = contour(f, R, 24);
        cd guess = acc.moment / (2 * PI * I);
        bool inside = guess.real() >= R.x0 && guess.real() <= R.x1 &&
                      guess.imag() >= R.y0 && guess.imag() <= R.y1;
        if (!inside) guess = cd(0.5 * (R.x0 + R.x1), 0.5 * (R.y0 + R.y1));
        double h = 1e-3 * std::max(std::min(wx, wy), 1e-6);
        cd r;
        if (secant(f, guess, guess + cd(h, 0.5 * h), r) && r.imag() > 0) { addRoot(roots, r); return; }
        if (depth > 16) { if (inside) addRoot(roots, guess); return; }
        // fall through: subdivide further and retry
    } else if (depth > 16 || std::max(wx, wy) < 1e-7) {
        cd c(0.5 * (R.x0 + R.x1), 0.5 * (R.y0 + R.y1));
        double h = 0.05 * std::max(std::min(wx, wy), 1e-8);
        for (int t = 0; t < 4; ++t) {
            cd s = c + 0.3 * cd(std::cos(t * PI / 2) * wx, std::sin(t * PI / 2) * wy);
            cd r;
            if (secant(f, s, s + cd(h, h), r) && r.imag() > 0) addRoot(roots, r);
        }
        return;
    }
    // split off-centre: for eps = 0 the spectrum is symmetric (w -> -conj w) and
    // purely growing roots lie exactly on Re w = 0, i.e. on a centred cut line
    const double frac = 0.4617;
    Rect A = R, B = R;
    if (wx >= wy) { A.x1 = B.x0 = R.x0 + frac * wx; }
    else          { A.y1 = B.y0 = R.y0 + frac * wy; }
    int nA = windingCount(f, A);
    int nB = n - nA;  // the shared edge cancels
    if (nA < 0 || nB < 0) { nA = windingCount(f, A); nB = windingCount(f, B); }
    locate(f, A, nA, roots, depth + 1);
    locate(f, B, nB, roots, depth + 1);
}

// all roots with Im w in [ymin, ymax], Re w in [-xmax, xmax]
static std::vector<cd> allRoots(const CFun& f, double xmax, double ymin, double ymax, int* count = nullptr) {
    Rect R{-xmax, xmax, ymin, ymax};
    int n = windingCount(f, R);
    if (count) *count = n;
    std::vector<cd> roots;
    locate(f, R, n, roots);
    std::sort(roots.begin(), roots.end(), [](cd a, cd b) { return a.imag() > b.imag(); });
    return roots;
}

// Two search boxes:
//  * shear box: |Re w| <= 1.2 kx U0 + small margin, Im w in [ymin, kx U0 + margin]
//    (Howard semicircle |w - k Ubar| <= k dU/2 for shear-driven modes). It contains
//    no plasma-frequency poles of the normalisation, so ymin can be very small.
//  * plasma box: full width |Re w| <= kx U0 + sqrt(1+k^2) + 0.5, Im w >= 1e-2,
//    to catch additional branches (e.g. Langmuir/acoustic resonances).
static Rect shearBox(const Par& p, double ymin) {
    double s = p.kx * p.U0;
    ymin = std::max(ymin, 0.01 * s);   // modes with growth < 1% of kx U0 are not sought
    return Rect{-1.2 * s - 0.02 * s - 1e-6, 1.2 * s + 0.02 * s + 1e-6, ymin, 1.05 * s + 0.02};
}
static Rect plasmaBox(const Par& p) {
    double xmax = p.kx * p.U0 + std::sqrt(1.0 + p.k * p.k) + 0.5;
    // bottom edge 0.01 w_pe: plasma-wave branches slower than that are not sought
    // (an edge closer to the axis runs into the shear continuum |Re w| < kx U0,
    //  where the critical layer makes D stiff and rapidly varying)
    return Rect{-xmax, xmax, std::max(1e-2, 0.01 * p.kx * p.U0), p.kx * p.U0 + 0.5};
}

// all roots in rectangle R; if the winding number is negative (aliasing near
// real-axis singularities), raise the bottom edge and retry
static std::vector<cd> rootsInBox(const CFun& f, Rect R, int* count = nullptr) {
    int n = windingCount(f, R);
    for (int t = 0; t < 4 && n < 0; ++t) {
        std::fprintf(stderr, "# warning: winding %d in box Im>=%g, raising bottom edge\n", n, R.y0);
        R.y0 *= 3.0;
        n = windingCount(f, R);
    }
    if (count) *count = n;
    std::vector<cd> roots;
    locate(f, R, n, roots);
    std::sort(roots.begin(), roots.end(), [](cd a, cd b) { return a.imag() > b.imag(); });
    return roots;
}

// union of shear-box and plasma-box roots, deduplicated, sorted by growth
static std::vector<cd> unstableRoots(const Par& p, double ymin, int* nshear = nullptr,
                                     int* nplasma = nullptr, bool plasma = true) {
    CFun f = [&](cd w) { return Dtanh(w, p); };
    std::vector<cd> all = rootsInBox(f, shearBox(p, ymin), nshear);
    if (plasma) {
        auto r2 = rootsInBox(f, plasmaBox(p), nplasma);
        for (auto& r : r2) addRoot(all, r);
    }
    std::sort(all.begin(), all.end(), [](cd a, cd b) { return a.imag() > b.imag(); });
    return all;
}

// ---------------------------------------------------------------------- modes
static void usage() {
    std::printf(
        "usage:\n"
        "  ekhi_es test\n"
        "  ekhi_es roots      k U0 d eps [ymin]\n"
        "  ekhi_es step       k U0 eps\n"
        "  ekhi_es scan       d dU eps kmin kmax nk [ymin]\n"
        "  ekhi_es scanall    d dU eps kmin kmax nk [ymin]   (all roots)\n"
        "  ekhi_es transition dU eps dmin dmax nd nk [ymin]\n");
}

static int modeRoots(int argc, char** argv) {
    if (argc < 6) { usage(); return 1; }
    Par p{atof(argv[2]), atof(argv[2]), atof(argv[3]), atof(argv[4]), atof(argv[5])};
    double ymin = (argc > 6) ? atof(argv[6]) : 1e-3;
    CFun f = [&](cd w) { return Dtanh(w, p); };
    int ns = 0, np = 0;
    g_nfev = 0;
    auto r = unstableRoots(p, ymin, &ns, &np, true);
    Rect S = shearBox(p, ymin), P = plasmaBox(p);
    std::printf("# k=%g U0=%g d=%g eps=%g\n", p.k, p.U0, p.d, p.eps);
    std::printf("# shear box  Re[%g,%g] Im[%g,%g]: winding %d\n", S.x0, S.x1, S.y0, S.y1, ns);
    std::printf("# plasma box Re[%g,%g] Im[%g,%g]: winding %d\n", P.x0, P.x1, P.y0, P.y1, np);
    std::printf("# distinct unstable roots: %zu   (D evaluations: RHS calls %d)\n", r.size(), g_nfev);
    std::printf("# Re(w)/w_pe          Im(w)/w_pe          |D|\n");
    for (auto& w : r) std::printf("%.10f %.10f %.2e\n", w.real(), w.imag(), std::abs(f(w)));
    return 0;
}

static int modeStep(int argc, char** argv) {
    if (argc < 5) { usage(); return 1; }
    Par p{atof(argv[2]), atof(argv[2]), atof(argv[3]), 1.0, atof(argv[4])};
    CFun f = [&](cd w) { return Dstep(w, p); };
    int n;
    Rect B = plasmaBox(p);
    auto r = rootsInBox(f, B, &n);
    std::printf("# step limit: k=%g U0=%g eps=%g winding=%d\n", p.k, p.U0, p.eps, n);
    for (auto& w : r) std::printf("%.10f %.10f\n", w.real(), w.imag());
    return 0;
}

// most unstable root at given parameters (argument principle, both boxes)
static bool mostUnstable(const Par& p, double ymin, cd& wbest, int& nroots, bool plasma = true) {
    auto r = unstableRoots(p, ymin, nullptr, nullptr, plasma);
    nroots = int(r.size());
    if (r.empty()) return false;
    wbest = r[0];
    return true;
}

static int modeScan(int argc, char** argv) {
    if (argc < 8) { usage(); return 1; }
    double d = atof(argv[2]), dU = atof(argv[3]), eps = atof(argv[4]);
    double kmin = atof(argv[5]), kmax = atof(argv[6]);
    int nk = atoi(argv[7]);
    // default bottom edge: well below the fluid estimate 0.19 U0/d of the growth rate
    double ymin = (argc > 8) ? atof(argv[8]) : std::min(1e-3, 0.01 * 0.5 * dU / std::max(d, 1.0));
    std::printf("# d=%g dU=%g eps=%g ymin=%g\n# k  Re(w)  Im(w)  n_unstable\n", d, dU, eps, ymin);
    for (int i = 0; i < nk; ++i) {
        double k = kmin * std::pow(kmax / kmin, nk > 1 ? double(i) / (nk - 1) : 0.0);
        Par p{k, k, 0.5 * dU, d, eps};
        cd w; int n = 0;
        if (mostUnstable(p, ymin, w, n))
            std::printf("%.6e %.8e %.8e %d\n", k, w.real(), w.imag(), n);
        else
            std::printf("%.6e %.8e %.8e %d\n", k, 0.0, 0.0, n);
        std::fflush(stdout);
    }
    return 0;
}

// every unstable root vs k (one line per root) -- maps additional branches
static int modeScanAll(int argc, char** argv) {
    if (argc < 8) { usage(); return 1; }
    double d = atof(argv[2]), dU = atof(argv[3]), eps = atof(argv[4]);
    double kmin = atof(argv[5]), kmax = atof(argv[6]);
    int nk = atoi(argv[7]);
    double ymin = (argc > 8) ? atof(argv[8]) : std::min(1e-3, 0.01 * 0.5 * dU / std::max(d, 1.0));
    std::printf("# d=%g dU=%g eps=%g ymin=%g\n# k  Re(w)  Im(w)  rank(1=fastest)\n", d, dU, eps, ymin);
    for (int i = 0; i < nk; ++i) {
        double k = kmin * std::pow(kmax / kmin, nk > 1 ? double(i) / (nk - 1) : 0.0);
        Par p{k, k, 0.5 * dU, d, eps};
        auto r = unstableRoots(p, ymin);
        for (size_t j = 0; j < r.size(); ++j)
            std::printf("%.6e %.8e %.8e %zu\n", k, r[j].real(), r[j].imag(), j + 1);
        std::fflush(stdout);
    }
    return 0;
}

// max over k of Im w, for each layer width d (coarse k grid + golden refinement
// along the dominant branch by secant continuation)
static int modeTransition(int argc, char** argv) {
    if (argc < 8) { usage(); return 1; }
    double dU = atof(argv[2]), eps = atof(argv[3]);
    double dmin = atof(argv[4]), dmax = atof(argv[5]);
    int nd = atoi(argv[6]), nk = atoi(argv[7]);
    double yfix = (argc > 8) ? atof(argv[8]) : -1.0;
    std::printf("# dU=%g eps=%g\n# d  k_max  Re(w)  Im(w)_max  Im*d/U0\n", dU, eps);
    for (int j = 0; j < nd; ++j) {
        double d = dmin * std::pow(dmax / dmin, nd > 1 ? double(j) / (nd - 1) : 0.0);
        double ymin = yfix > 0 ? yfix : std::min(1e-3, 0.01 * 0.5 * dU / std::max(d, 1.0));
        double kmin = 0.05 / std::max(d, 1.0), kmax = 2.5;
        std::vector<double> ks(nk), gs(nk, 0.0);
        std::vector<cd> ws(nk, 0.0);
        for (int i = 0; i < nk; ++i) {
            ks[i] = kmin * std::pow(kmax / kmin, double(i) / (nk - 1));
            Par p{ks[i], ks[i], 0.5 * dU, d, eps};
            int n; cd w;
            // plasma-frequency branches only matter for thin layers; skipping the
            // full-width box for d >= 3 saves most of the cost (L = 15 d)
            if (mostUnstable(p, ymin, w, n, d < 3.0)) { ws[i] = w; gs[i] = w.imag(); }
        }
        int im = int(std::max_element(gs.begin(), gs.end()) - gs.begin());
        double kbest = ks[im]; cd wbest = ws[im];
        if (gs[im] > 0 && im > 0 && im < nk - 1) {
            // golden-section search on log k with secant continuation of the root
            double a = std::log(ks[im - 1]), b = std::log(ks[im + 1]);
            const double gr = 0.6180339887498949;
            cd wseed = wbest;
            auto G = [&](double lk, cd& wout) {
                double k = std::exp(lk);
                Par p{k, k, 0.5 * dU, d, eps};
                CFun f = [&](cd w) { return Dtanh(w, p); };
                cd r;
                if (secant(f, wseed, wseed * cd(1.001, 0.001), r) && r.imag() > 0) { wout = r; return r.imag(); }
                wout = wseed; return -1.0;
            };
            double x1 = b - gr * (b - a), x2 = a + gr * (b - a);
            cd w1, w2;
            double g1 = G(x1, w1), g2 = G(x2, w2);
            for (int it = 0; it < 30 && (b - a) > 1e-4; ++it) {
                if (g1 > g2) { b = x2; x2 = x1; g2 = g1; w2 = w1; x1 = b - gr * (b - a); wseed = w2; g1 = G(x1, w1); }
                else         { a = x1; x1 = x2; g1 = g2; w1 = w2; x2 = a + gr * (b - a); wseed = w1; g2 = G(x2, w2); }
            }
            double xb = (g1 > g2) ? x1 : x2;
            double gb = std::max(g1, g2);
            if (gb > gs[im]) { kbest = std::exp(xb); wbest = (g1 > g2) ? w1 : w2; }
        }
        std::printf("%.6e %.6e %.8e %.8e %.6e\n", d, kbest, wbest.real(), wbest.imag(),
                    wbest.imag() * d / (0.5 * dU));
        std::fflush(stdout);
    }
    return 0;
}

// ---------------------------------------------------------------------- tests
static int modeTest() {
    int fails = 0;
    auto check = [&](const char* name, double got, double ref, double tol) {
        bool ok = std::fabs(got - ref) <= tol * std::max(1.0, std::fabs(ref));
        std::printf("[%s] %-58s got %.8f  ref %.8f\n", ok ? "PASS" : "FAIL", name, got, ref);
        if (!ok) ++fails;
    };
    // 1. compound matrix identity: tr C = 3 tr A
    {
        cd A[4][4], C[6][6];
        Par p{0.7, 0.7, 1.3, 0.4, 0.2};
        Mmat(0.13, cd(0.3, 0.2), p, A);
        compound(A, C);
        cd ta = 0, tc = 0;
        for (int i = 0; i < 4; ++i) ta += A[i][i];
        for (int i = 0; i < 6; ++i) tc += C[i][i];
        check("trace(compound) = 3 trace(M)", std::abs(tc - 3.0 * ta), 0.0, 1e-12);
    }
    // 2. step-limit closed form (eps=0) vs 3x3 determinant at the known root
    {
        Par p{0.8, 0.8, 2.0, 1.0, 0.0};
        CFun f = [&](cd w) { return Dstep(w, p); };
        cd r;
        secant(f, cd(0.2, 0.1), cd(0.21, 0.11), r);
        check("step root k=0.8 dU=4 eps=0: Re w", r.real(), 0.21955, 2e-5);
        check("step root k=0.8 dU=4 eps=0: Im w", r.imag(), 0.11981, 2e-5);
        cd O1 = r - 1.6, O2 = r + 1.6;
        cd k1 = std::sqrt(0.64 + 1.0 - O1 * O1), k2 = std::sqrt(0.64 + 1.0 - O2 * O2);
        cd g1 = 1.0 / (1.0 - O1 * O1), g2 = 1.0 / (1.0 - O2 * O2);
        cd res = (k1 * g1 + k2 * g2) * (g1 + g2 - 2.0) - 0.8 * (g1 - g2) * (g1 - g2);
        check("closed form (9.6) residual at that root", std::abs(res), 0.0, 1e-8);
    }
    // 3. tanh shooting converges to the step root as d -> 0 (eps = 0.3)
    {
        Par ps{0.5, 0.5, 1.0, 1.0, 0.3};
        CFun fs = [&](cd w) { return Dstep(w, ps); };
        cd rs;
        secant(fs, cd(-0.008, 0.36), cd(-0.007, 0.355), rs);
        Par pt{0.5, 0.5, 1.0, 1e-3, 0.3};
        CFun ft = [&](cd w) { return Dtanh(w, pt); };
        cd rt;
        secant(ft, rs, rs * cd(1.01, 0.0), rt);
        check("eps=0.3: tanh(d=1e-3) vs step, Im w", rt.imag(), rs.imag(), 2e-3);
        check("eps=0.3: tanh(d=1e-3) vs step, Re w", rt.real(), rs.real(), 2e-3);
    }
    // 4. incompressible (k lambda << 1) tanh limit: Michalke max 0.1897 U0/d at kd=0.4446
    {
        double d = 50.0, U0 = 0.5, k = 0.4446 / d;
        Par p{k, k, U0, d, 0.0};
        CFun f = [&](cd w) { return Dtanh(w, p); };
        cd r, g(0.0, 0.17 * U0 / d);
        secant(f, g, g * 1.05, r);
        check("Michalke tanh: Im w * d/U0", r.imag() * d / U0, 0.1897, 1e-3);
        check("Michalke tanh: Re w", r.real(), 0.0, 1e-8);
    }
    // 5. argument principle: count unstable roots of the step relation
    {
        Par p{0.8, 0.8, 2.0, 1.0, 0.0};
        CFun f = [&](cd w) { return Dstep(w, p); };
        int n;
        auto r = allRoots(f, 3.0, 1e-3, 3.0, &n);
        check("argument principle: # step roots (k=0.8,dU=4)", n, 2, 0);
        check("argument principle: located roots", double(r.size()), 2, 0);
    }
    std::printf("%s (%d failure%s)\n", fails ? "SOME TESTS FAILED" : "ALL TESTS PASSED", fails,
                fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }
    std::string m = argv[1];
    if (m == "test") return modeTest();
    if (m == "roots") return modeRoots(argc, argv);
    if (m == "step") return modeStep(argc, argv);
    if (m == "scan") return modeScan(argc, argv);
    if (m == "transition") return modeTransition(argc, argv);
    if (m == "scanall") return modeScanAll(argc, argv);
    usage();
    return 1;
}

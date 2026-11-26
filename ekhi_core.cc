// ekhi_core.cc -- numerical core: profiles, Chebyshev, LU, Newton eigen-solver, shooting.
#include "ekhi.h"

// ================================================================== parameters
double kappa, theta, qpar, eps, xn, lnw, Ry, ub, Mach, Gam;
char closure;

void reset_parameters()
{
  kappa = 0.4; theta = 0.0; qpar = 0.0; eps = 0.0; xn = 0.0; lnw = 1.0;
  Ry = 0.0; ub = 0.0; closure = 'P'; Mach = 1.0e300; Gam = 5.0 / 3.0;
}

// ================================================================== profiles
double cos2th() { double ct = cos(theta); return ct * ct; }

double nu_x(double x)  { return 1.0 + eps * tanh((x - xn) / lnw); }
double dnu_x(double x) { double t = tanh((x - xn) / lnw); return eps * (1.0 - t * t) / lnw; }
double g_x(double x)
{
  double v = Ry * (ub + tanh(x));
  if (closure == 'T') v += dnu_x(x) / (Gam * Mach * Mach * nu_x(x));
  return v;
}
double G_x(double x) { return g_x(x) * dnu_x(x) / cos2th(); }

double nu_s(double s)
{
  if (1.0 - s * s < 1e-14) return 1.0 + eps * (s > 0 ? 1.0 : -1.0);
  return nu_x(atanh(s));
}
// d nu/ds = nu_x / (1 - s^2). Endpoint limits: lnw = 1 -> eps exp(+-2 xn); lnw < 1 -> 0.
double dnu_s(double s)
{
  double T = 1.0 - s * s;
  if (T < 1e-14) {
    if (lnw > 1.0) {
      std::cerr << "dnu_s: mapped form requires lnw <= 1; use the direct solver\n";
      exit(1);
    }
    if (lnw == 1.0) return eps * exp((s > 0 ? 2.0 : -2.0) * xn);
    return 0.0;
  }
  return dnu_x(atanh(s)) / T;
}
double g_s(double s)
{
  double v = Ry * (ub + s);
  if (closure == 'T') v += (1.0 - s * s) * dnu_s(s) / (Gam * Mach * Mach * nu_s(s));
  return v;
}
cplx P_x(double x, cplx c)
{
  cplx W = tanh(x) - c;
  return nu_x(x) * W * W - qpar;
}

// ================================================================== arrays
double** new_rmat(int n, int m)
{
  double** A = new double*[n];
  for (int i = 0; i < n; i++) { A[i] = new double[m]; for (int j = 0; j < m; j++) A[i][j] = 0.0; }
  return A;
}
void del_rmat(double** A, int n) { for (int i = 0; i < n; i++) delete[] A[i]; delete[] A; }
cplx** new_cmat(int n, int m)
{
  cplx** A = new cplx*[n];
  for (int i = 0; i < n; i++) { A[i] = new cplx[m]; for (int j = 0; j < m; j++) A[i][j] = 0.0; }
  return A;
}
void del_cmat(cplx** A, int n) { for (int i = 0; i < n; i++) delete[] A[i]; delete[] A; }

// ================================================================== Chebyshev
// s_j = cos(j pi/N); D_ij = (c_i/c_j)(-1)^(i+j)/(s_i - s_j), D_ii = -sum_{j!=i} D_ij
void cheb(int N, double* s, double** D)
{
  for (int j = 0; j <= N; j++) s[j] = cos(PI * j / N);
  for (int i = 0; i <= N; i++) {
    double ci = (i == 0 || i == N) ? 2.0 : 1.0, rowsum = 0.0;
    for (int j = 0; j <= N; j++) {
      if (i == j) continue;
      double cj = (j == 0 || j == N) ? 2.0 : 1.0;
      double sgn = ((i + j) % 2 == 0) ? 1.0 : -1.0;
      D[i][j] = ci / cj * sgn / (s[i] - s[j]);
      rowsum += D[i][j];
    }
    D[i][i] = -rowsum;
  }
}

void matmul(double** A, double** B, double** C, int n)
{
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      double sum = 0.0;
      for (int k = 0; k < n; k++) sum += A[i][k] * B[k][j];
      C[i][j] = sum;
    }
}

// p(t) = sum w_j f_j/(t-s_j) / sum w_j/(t-s_j),  w_j = (-1)^j delta_j
cplx bary(int N, const double* s, const cplx* f, double t)
{
  cplx num = 0.0; double den = 0.0;
  for (int j = 0; j <= N; j++) {
    double dt = t - s[j];
    if (dt == 0.0) return f[j];
    double w = (j % 2 == 0) ? 1.0 : -1.0;
    if (j == 0 || j == N) w *= 0.5;
    num += f[j] * (w / dt);
    den += w / dt;
  }
  return num / den;
}

// ================================================================== complex LU
int lu_decomp(cplx** A, int n, int* piv)
{
  for (int k = 0; k < n; k++) {
    int p = k; double amax = std::abs(A[k][k]);
    for (int i = k + 1; i < n; i++) if (std::abs(A[i][k]) > amax) { amax = std::abs(A[i][k]); p = i; }
    if (amax == 0.0) return 1;
    piv[k] = p;
    if (p != k) { cplx* tmp = A[k]; A[k] = A[p]; A[p] = tmp; }
    for (int i = k + 1; i < n; i++) {
      A[i][k] /= A[k][k];
      cplx lik = A[i][k];
      for (int j = k + 1; j < n; j++) A[i][j] -= lik * A[k][j];
    }
  }
  return 0;
}
void lu_solve(cplx** LU, int n, const int* piv, cplx* b)
{
  for (int k = 0; k < n; k++) { int p = piv[k]; if (p != k) { cplx t = b[k]; b[k] = b[p]; b[p] = t; } }
  for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) b[i] -= LU[i][j] * b[j];
  for (int i = n - 1; i >= 0; i--) {
    for (int j = i + 1; j < n; j++) b[i] -= LU[i][j] * b[j];
    b[i] /= LU[i][i];
  }
}

// ================================================================== operators
// Mapped form, s = tanh x, xi = (1-s^2)^(kappa/2) phi:
//  T P phi'' + [T P_s - 2(1+kappa) s P] phi' - [kappa(kappa+1) P + kappa s P_s - g nu_s/cos^2] phi = 0
// with P = c^2 nu + c(-2 nu s) + (nu s^2 - q),  P_s = c^2 nu_s + c(-2 nu_s s - 2 nu) + (nu_s s^2 + 2 nu s).
void build_mapped(int N, double* s, double** L0, double** L1, double** L2)
{
  int n = N + 1;
  double** D = new_rmat(n, n);
  double** D2 = new_rmat(n, n);
  cheb(N, s, D);
  matmul(D, D, D2, n);
  double** L[3] = {L0, L1, L2};
  for (int i = 0; i < n; i++) {
    double si = s[i], T = 1.0 - si * si, nu = nu_s(si), nus = dnu_s(si);
    double Pj[3]  = {nu * si * si - qpar, -2.0 * nu * si, nu};
    double Psj[3] = {nus * si * si + 2.0 * nu * si, -2.0 * nus * si - 2.0 * nu, nus};
    for (int k = 0; k < 3; k++) {
      double a2 = T * Pj[k];
      double a1 = T * Psj[k] - 2.0 * (1.0 + kappa) * si * Pj[k];
      double a0 = -(kappa * (kappa + 1.0) * Pj[k] + kappa * si * Psj[k]);
      for (int j = 0; j < n; j++) L[k][i][j] = a2 * D2[i][j] + a1 * D[i][j];
      L[k][i][i] += a0;
    }
    L0[i][i] += g_s(si) * nus / cos2th();
  }
  del_rmat(D, n); del_rmat(D2, n);
}

// Direct form on x in [-X, X], grid x = X sinh(beta s)/sinh(beta):
//   Dx diag(P) Dx - kappa^2 diag(P) + diag(G),  P = c^2 nu + c(-2 nu t) + (nu t^2 - q),  t = tanh x
// Rows 0 (x=+X) and N (x=-X): Robin conditions xi' + kappa xi = 0 and xi' - kappa xi = 0.
void build_direct(int N, double X, double hfac, double* x, double** L0, double** L1, double** L2,
                  double** Dx)
{
  int n = N + 1;
  double* s = new double[n];
  double** D = new_rmat(n, n);
  cheb(N, s, D);
  // choose beta so that the spacing at x = 0 is h0 = min(1, lnw)/hfac
  double h0 = (lnw < 1.0 ? lnw : 1.0) / hfac;
  double lo = 1e-8, hi = 200.0, beta = 1e-8;
  if (X * PI / N > h0) {
    for (int it = 0; it < 200; it++) {
      beta = 0.5 * (lo + hi);
      double f = X * beta / sinh(beta) * PI / N - h0;
      if (f > 0) lo = beta; else hi = beta;
    }
  }
  double* xs = new double[n];
  for (int j = 0; j < n; j++) {
    x[j]  = X * sinh(beta * s[j]) / sinh(beta);
    xs[j] = X * beta * cosh(beta * s[j]) / sinh(beta);
  }
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) Dx[i][j] = D[i][j] / xs[i];
  double** L[3] = {L0, L1, L2};
  double* a = new double[n];
  for (int k = 0; k < 3; k++) {
    for (int j = 0; j < n; j++) {
      double t = tanh(x[j]), nu = nu_x(x[j]);
      a[j] = (k == 2) ? nu : (k == 1 ? -2.0 * nu * t : nu * t * t - qpar);
    }
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++) {
        double sum = 0.0;
        for (int m = 0; m < n; m++) sum += Dx[i][m] * a[m] * Dx[m][j];
        L[k][i][j] = sum;
      }
    for (int i = 0; i < n; i++) L[k][i][i] -= kappa * kappa * a[i];
  }
  for (int i = 0; i < n; i++) L0[i][i] += G_x(x[i]);
  for (int j = 0; j < n; j++) {               // boundary rows
    L1[0][j] = L2[0][j] = L1[N][j] = L2[N][j] = 0.0;
    L0[0][j] = Dx[0][j]; L0[N][j] = Dx[N][j];
  }
  L0[0][0] += kappa; L0[N][N] -= kappa;
  delete[] a; delete[] xs; delete[] s; del_rmat(D, n);
}

// ================================================================== Newton for L(c) phi = 0
// Unknowns (phi, c); equations L(c) phi = 0 and phi[m] = 1.
// Jacobian [[L(c), (L1 + 2 c L2) phi], [e_m^T, 0]].
int newton_qep(int n, double** L0, double** L1, double** L2, cplx& c, cplx* phi, int maxit, double tol)
{
  int nn = n + 1;
  cplx** J = new_cmat(nn, nn);
  cplx* r = new cplx[nn];
  int* piv = new int[nn];
  // seed phi by one step of inverse iteration: L(c) phi = (1,...,1)
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) J[i][j] = L0[i][j] + c * L1[i][j] + c * c * L2[i][j];
  for (int i = 0; i < n; i++) phi[i] = 1.0;
  if (lu_decomp(J, n, piv) != 0) { del_cmat(J, nn); delete[] r; delete[] piv; return -1; }
  lu_solve(J, n, piv, phi);
  int m = 0;
  for (int i = 1; i < n; i++) if (std::abs(phi[i]) > std::abs(phi[m])) m = i;
  cplx scale = phi[m];
  for (int i = 0; i < n; i++) phi[i] /= scale;

  int status = -1;
  double prev = 1e300;
  for (int it = 1; it <= maxit; it++) {
    for (int i = 0; i < n; i++) {
      cplx Lphi = 0.0, dLphi = 0.0;
      for (int j = 0; j < n; j++) {
        cplx Lij = L0[i][j] + c * L1[i][j] + c * c * L2[i][j];
        J[i][j] = Lij;
        Lphi  += Lij * phi[j];
        dLphi += (L1[i][j] + 2.0 * c * L2[i][j]) * phi[j];
      }
      J[i][n] = dLphi;
      r[i] = -Lphi;
    }
    for (int j = 0; j < nn; j++) J[n][j] = 0.0;
    J[n][m] = 1.0;
    r[n] = -(phi[m] - 1.0);
    if (lu_decomp(J, nn, piv) != 0) break;
    lu_solve(J, nn, piv, r);
    for (int i = 0; i < n; i++) phi[i] += r[i];
    c += r[n];
    if (!(std::abs(c) < 1e6)) break;               // diverged (also catches NaN)
    double dc = std::abs(r[n]) / (1.0 + std::abs(c));
    if (dc < tol) { status = it; break; }
    // round-off floor: the update is already small and has stopped decreasing
    if (dc < 1e-8 && dc > 0.5 * prev) { status = it; break; }
    prev = dc;
  }
  del_cmat(J, nn); delete[] r; delete[] piv;
  return status;
}

// ================================================================== shooting
// y = (xi, F = P xi'):  xi' = F/P,  F' = kappa^2 P xi - G xi
static void rhs(double x, cplx c, const cplx* y, cplx* f)
{
  cplx P = P_x(x, c);
  f[0] = y[1] / P;
  f[1] = kappa * kappa * P * y[0] - G_x(x) * y[0];
}

// Dormand-Prince 5(4) adaptive integration of y from x0 to x1 (complex, 2 components).
static void dopri(cplx c, double x0, double x1, cplx* y, double rtol, double atol, int& nfev)
{
  static const double a21 = 1.0/5, a31 = 3.0/40, a32 = 9.0/40,
    a41 = 44.0/45, a42 = -56.0/15, a43 = 32.0/9,
    a51 = 19372.0/6561, a52 = -25360.0/2187, a53 = 64448.0/6561, a54 = -212.0/729,
    a61 = 9017.0/3168, a62 = -355.0/33, a63 = 46732.0/5247, a64 = 49.0/176, a65 = -5103.0/18656,
    b1 = 35.0/384, b3 = 500.0/1113, b4 = 125.0/192, b5 = -2187.0/6784, b6 = 11.0/84,
    e1 = 35.0/384 - 5179.0/57600, e3 = 500.0/1113 - 7571.0/16695, e4 = 125.0/192 - 393.0/640,
    e5 = -2187.0/6784 + 92097.0/339200, e6 = 11.0/84 - 187.0/2100, e7 = -1.0/40;
  static const double c2 = 1.0/5, c3 = 3.0/10, c4 = 4.0/5, c5 = 8.0/9;
  double dir = (x1 > x0) ? 1.0 : -1.0;
  double h = 0.01 * dir, x = x0;
  cplx k1[2], k2[2], k3[2], k4[2], k5[2], k6[2], k7[2], yt[2], ynew[2];
  rhs(x, c, y, k1); nfev++;
  while (dir * (x1 - x) > 1e-14) {
    if (dir * (x + h - x1) > 0) h = x1 - x;
    for (int i = 0; i < 2; i++) yt[i] = y[i] + h * a21 * k1[i];
    rhs(x + c2 * h, c, yt, k2);
    for (int i = 0; i < 2; i++) yt[i] = y[i] + h * (a31 * k1[i] + a32 * k2[i]);
    rhs(x + c3 * h, c, yt, k3);
    for (int i = 0; i < 2; i++) yt[i] = y[i] + h * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]);
    rhs(x + c4 * h, c, yt, k4);
    for (int i = 0; i < 2; i++) yt[i] = y[i] + h * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]);
    rhs(x + c5 * h, c, yt, k5);
    for (int i = 0; i < 2; i++) yt[i] = y[i] + h * (a61 * k1[i] + a62 * k2[i] + a63 * k3[i] + a64 * k4[i] + a65 * k5[i]);
    rhs(x + h, c, yt, k6);
    for (int i = 0; i < 2; i++) ynew[i] = y[i] + h * (b1 * k1[i] + b3 * k3[i] + b4 * k4[i] + b5 * k5[i] + b6 * k6[i]);
    rhs(x + h, c, ynew, k7);
    nfev += 6;
    double err = 0.0;
    for (int i = 0; i < 2; i++) {
      cplx e = h * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] + e7 * k7[i]);
      double sc = atol + rtol * std::max(std::abs(y[i]), std::abs(ynew[i]));
      double ei = std::abs(e) / sc;
      if (ei > err) err = ei;
    }
    if (err <= 1.0) {                                   // accept
      x += h;
      y[0] = ynew[0]; y[1] = ynew[1];
      k1[0] = k7[0]; k1[1] = k7[1];                     // FSAL
    }
    double fac = (err > 0) ? 0.9 * pow(err, -0.2) : 5.0;
    if (fac > 5.0) fac = 5.0;
    if (fac < 0.2) fac = 0.2;
    h *= fac;
    if (std::abs(h) < 1e-12) { std::cerr << "dopri: step too small\n"; return; }
  }
}

double shoot_X()
{
  double X = 12.0;
  if (12.0 * lnw + fabs(xn) > X) X = 12.0 * lnw + fabs(xn);
  if (12.0 / kappa > X) X = 12.0 / kappa;
  return X;
}

// D(c) = F+ xi- - F- xi+ at x = xm ; zero iff the two decaying solutions match.
cplx shoot_mismatch(cplx c, double X, double xm, int& nfev)
{
  cplx yp[2], ym[2];
  double amp = exp(-kappa * X);
  yp[0] = amp; yp[1] = -kappa * P_x(X, c) * amp;
  ym[0] = amp; ym[1] =  kappa * P_x(-X, c) * amp;
  dopri(c,  X, xm, yp, 1e-10, 1e-14, nfev);
  dopri(c, -X, xm, ym, 1e-10, 1e-14, nfev);
  return yp[1] * ym[0] - ym[1] * yp[0];
}

// complex secant iteration on D(c) = 0
int shoot_secant(cplx& c, double X, int maxit, double tol, int& nfev)
{
  cplx c0 = c, c1 = c * (1.0 + 1e-4) + cplx(0.0, 1e-4);
  cplx D0 = shoot_mismatch(c0, X, 0.0, nfev), D1 = shoot_mismatch(c1, X, 0.0, nfev);
  for (int it = 1; it <= maxit; it++) {
    if (D1 == D0) break;
    cplx c2 = c1 - D1 * (c1 - c0) / (D1 - D0);
    c0 = c1; D0 = D1; c1 = c2;
    if (!(std::abs(c1) < 1e6)) break;
    if (std::abs(c1 - c0) < tol * (1.0 + std::abs(c1))) { c = c1; return it; }
    D1 = shoot_mismatch(c1, X, 0.0, nfev);
  }
  return -1;
}

// ================================================================== high-level solves
cplx c_step()
{
  double rad = 1.0 - eps * eps - qpar - eps * Ry * ub / (kappa * cos2th());
  if (rad < 0.01) rad = 0.01;
  return cplx(eps, sqrt(rad));
}

int solve_mapped(int N, cplx& c, cplx* phi)
{
  int n = N + 1;
  double* s = new double[n];
  double** L0 = new_rmat(n, n); double** L1 = new_rmat(n, n); double** L2 = new_rmat(n, n);
  build_mapped(N, s, L0, L1, L2);
  cplx* ph = (phi != 0) ? phi : new cplx[n];
  int it = newton_qep(n, L0, L1, L2, c, ph, 60, 1e-12);
  if (phi == 0) delete[] ph;
  delete[] s; del_rmat(L0, n); del_rmat(L1, n); del_rmat(L2, n);
  return it;
}

// converged at N and agrees (relative rtol) at 1.5N and 2N
int solve_mapped_checked(int N, cplx& c, double rtol)
{
  if (solve_mapped(N, c, 0) < 0) return 0;
  int Ns[2] = {(3 * N) / 2, 2 * N};
  for (int k = 0; k < 2; k++) {
    cplx ck = c;
    if (solve_mapped(Ns[k], ck, 0) < 0) return 0;
    if (std::abs(ck - c) > rtol * (1.0 + std::abs(c))) return 0;
  }
  return 1;
}

int solve_direct(int N, double X, double hfac, cplx& c, cplx* xi, double* xgrid)
{
  int n = N + 1;
  double** L0 = new_rmat(n, n); double** L1 = new_rmat(n, n); double** L2 = new_rmat(n, n);
  double** Dx = new_rmat(n, n);
  build_direct(N, X, hfac, xgrid, L0, L1, L2, Dx);
  int it = newton_qep(n, L0, L1, L2, c, xi, 60, 1e-12);
  del_rmat(L0, n); del_rmat(L1, n); del_rmat(L2, n); del_rmat(Dx, n);
  return it;
}

// Eigenvalue error ~ rho^(-2N) (observed: twice the interpolation rate), so N ~ ln(1/tol)/(2 ln rho);
// rho from the nearest singular point s* = c, c +- sqrt(q)
int N_needed(cplx c, double tol)
{
  cplx cand[3] = {c, c + sqrt(qpar), c - sqrt(qpar)};
  double rho = 1e300;
  for (int k = 0; k < 3; k++) {
    cplx w = cand[k] + std::sqrt(cand[k] * cand[k] - 1.0);
    if (std::abs(w) < 1.0) w = cand[k] - std::sqrt(cand[k] * cand[k] - 1.0);
    if (std::abs(w) < rho) rho = std::abs(w);
  }
  int N = (int)(log(1.0 / tol) / (2.0 * log(rho))) + 1;
  if (N < 32) N = 32;
  if (N > 1024) N = 1024;
  return N;
}

double semicircle_R2()
{
  double numax = -1e300, numin = 1e300, Gmin = 1e300;
  for (int i = 0; i <= 40000; i++) {
    double x = -40.0 + 80.0 * i / 40000.0;
    double nu = nu_x(x), G = G_x(x);
    if (nu > numax) numax = nu;
    if (nu < numin) numin = nu;
    if (G < Gmin) Gmin = G;
  }
  double extra = (Gmin < 0) ? -Gmin / (kappa * kappa * numin) : 0.0;
  return 1.0 - qpar / numax + extra;
}

// Newton from a grid of seeds c = cr + i ci; keeps distinct roots with Im c > 1e-3.
int find_modes(int N, int nr, int ni, cplx* roots, int maxroots)
{
  int n = N + 1, count = 0;
  double* s = new double[n];
  double** L0 = new_rmat(n, n); double** L1 = new_rmat(n, n); double** L2 = new_rmat(n, n);
  build_mapped(N, s, L0, L1, L2);
  cplx* phi = new cplx[n];
  double R = sqrt(fabs(semicircle_R2())) + 0.05;
  for (int a = 0; a < nr; a++)
    for (int b = 0; b < ni; b++) {
      cplx c(-0.95 + 1.9 * (a + 0.5) / nr, R * (b + 0.5) / ni);
      if (newton_qep(n, L0, L1, L2, c, phi, 60, 1e-12) < 0) continue;
      if (c.imag() < 1e-3 || std::abs(c) > 2.0) continue;
      int dup = 0;
      for (int k = 0; k < count; k++) if (std::abs(roots[k] - c) < 1e-7) dup = 1;
      if (!dup && count < maxroots) roots[count++] = c;
    }
  delete[] phi; delete[] s; del_rmat(L0, n); del_rmat(L1, n); del_rmat(L2, n);
  return count;
}

// ================================================================== eigenfunctions
void reconstruct_xi(int N, const double* s, const cplx* phi, int nx, double X, double* x,
                    cplx* xi, cplx* dxi)
{
  int n = N + 1;
  double** D = new_rmat(n, n);
  double* stmp = new double[n];
  cheb(N, stmp, D);
  cplx* dphi = new cplx[n];
  for (int i = 0; i < n; i++) { dphi[i] = 0.0; for (int j = 0; j < n; j++) dphi[i] += D[i][j] * phi[j]; }
  int imax = 0;
  for (int k = 0; k < nx; k++) {
    x[k] = -X + 2.0 * X * k / (nx - 1);
    double sk = tanh(x[k]), T = 1.0 - sk * sk;
    cplx p = bary(N, s, phi, sk), ps = bary(N, s, dphi, sk);
    double f = pow(T, 0.5 * kappa);
    xi[k]  = f * p;                                   // xi = T^(k/2) phi
    dxi[k] = f * (T * ps - kappa * sk * p);           // xi_x = T^(k/2) (T phi_s - k s phi)
    if (std::abs(xi[k]) > std::abs(xi[imax])) imax = k;
  }
  cplx norm = xi[imax];
  for (int k = 0; k < nx; k++) { xi[k] /= norm; dxi[k] /= norm; }
  delete[] dphi; delete[] stmp; del_rmat(D, n);
}

double trapz(int n, const double* x, const double* f)
{
  double sum = 0.0;
  for (int i = 0; i < n - 1; i++) sum += 0.5 * (f[i] + f[i + 1]) * (x[i + 1] - x[i]);
  return sum;
}

// | int P(|xi'|^2 + k^2|xi|^2) - int G|xi|^2 | / int |P|(|xi'|^2 + k^2|xi|^2)
double identity_residual(int nx, const double* x, const cplx* xi, const cplx* dxi, cplx c)
{
  double* fr = new double[nx]; double* fi = new double[nx]; double* fa = new double[nx];
  for (int k = 0; k < nx; k++) {
    double w = std::norm(dxi[k]) + kappa * kappa * std::norm(xi[k]);
    cplx P = P_x(x[k], c);
    cplx v = P * w - G_x(x[k]) * std::norm(xi[k]);
    fr[k] = v.real(); fi[k] = v.imag(); fa[k] = std::abs(P) * w;
  }
  double res = std::abs(cplx(trapz(nx, x, fr), trapz(nx, x, fi))) / trapz(nx, x, fa);
  delete[] fr; delete[] fi; delete[] fa;
  return res;
}

double rms_width(int nx, const double* x, const cplx* xi)
{
  double* w = new double[nx]; double* wx = new double[nx];
  for (int k = 0; k < nx; k++) { w[k] = std::norm(xi[k]); wx[k] = x[k] * w[k]; }
  double m0 = trapz(nx, x, w), xbar = trapz(nx, x, wx) / m0;
  for (int k = 0; k < nx; k++) wx[k] = (x[k] - xbar) * (x[k] - xbar) * w[k];
  double var = trapz(nx, x, wx) / m0;
  delete[] w; delete[] wx;
  return sqrt(var);
}

// first-order shift (bilinear, no conjugates): dc = - int dG xi^2 / int 2 nu W (xi'^2 + k^2 xi^2)
cplx pert_dc(int nx, const double* x, const cplx* xi, const cplx* dxi, cplx c, const double* dG)
{
  double *nr = new double[nx], *ni = new double[nx], *dr = new double[nx], *di = new double[nx];
  for (int k = 0; k < nx; k++) {
    cplx num = dG[k] * xi[k] * xi[k];
    cplx W = tanh(x[k]) - c;
    cplx den = 2.0 * nu_x(x[k]) * W * (dxi[k] * dxi[k] + kappa * kappa * xi[k] * xi[k]);
    nr[k] = num.real(); ni[k] = num.imag(); dr[k] = den.real(); di[k] = den.imag();
  }
  cplx num(trapz(nx, x, nr), trapz(nx, x, ni)), den(trapz(nx, x, dr), trapz(nx, x, di));
  delete[] nr; delete[] ni; delete[] dr; delete[] di;
  return -num / den;
}

// ================================================================== pure ERTI (U0 = 0)
// Lengths in L_n, sigma in |a_z|/L_n, nu = 1 + epsn tanh(zhat), asign = sign(a_z):
//   sigma Op(nu) phi - qhat Op(1) phi + khat^2 asign nu_s phi = 0,  nu_s = epsn
//   Op(p) phi = T p phi'' + [T p_s - 2(1+k) s p] phi' - [k(k+1) p + k s p_s] phi
// Linear in sigma (L2 = 0). Returns 1 and the most negative converged sigma if unstable.
int solve_pure_erti(int N, double khat, double qhat, double epsn, double asign, double& sigma)
{
  int found = 0;
  double best = 0.0;
  double lb = -fabs(epsn) / (1.0 - fabs(epsn));     // Rayleigh-quotient lower bound
  for (int pass = 0; pass < 2; pass++) {
    int NN = (pass == 0) ? N : 2 * N, n = NN + 1;
    double* s = new double[n];
    double** D = new_rmat(n, n); double** D2 = new_rmat(n, n);
    cheb(NN, s, D); matmul(D, D, D2, n);
    double** L0 = new_rmat(n, n); double** L1 = new_rmat(n, n); double** L2 = new_rmat(n, n);
    for (int i = 0; i < n; i++) {
      double si = s[i], T = 1.0 - si * si, nu = 1.0 + epsn * si, nus = epsn;
      for (int j = 0; j < n; j++) {
        L1[i][j] = T * nu * D2[i][j] + (T * nus - 2.0 * (1.0 + khat) * si * nu) * D[i][j];
        L0[i][j] = -qhat * (T * D2[i][j] - 2.0 * (1.0 + khat) * si * D[i][j]);
      }
      L1[i][i] -= khat * (khat + 1.0) * nu + khat * si * nus;
      L0[i][i] += qhat * khat * (khat + 1.0) + khat * khat * asign * nus;
    }
    cplx* phi = new cplx[n];
    if (pass == 0) {
      for (int k = 0; k < 40; k++) {                  // seeds in [lb, 0)
        cplx sg = lb * (k + 0.5) / 40.0;
        if (newton_qep(n, L0, L1, L2, sg, phi, 60, 1e-12) < 0) continue;
        if (fabs(sg.imag()) > 1e-8 || sg.real() >= -1e-10) continue;
        if (sg.real() < best) { best = sg.real(); found = 1; }
      }
    } else if (found) {                               // confirm at 2N
      cplx sg = best;
      if (newton_qep(n, L0, L1, L2, sg, phi, 60, 1e-12) < 0 || std::abs(sg - best) > 1e-6 * fabs(best)) found = 0;
      else best = sg.real();
    }
    delete[] phi; delete[] s; del_rmat(D, n); del_rmat(D2, n);
    del_rmat(L0, n); del_rmat(L1, n); del_rmat(L2, n);
  }
  sigma = best;
  return found;
}

// ================================================================== utilities
double drive_J(double xn_, double ln_)
{
  int n = 40001;
  double* sg = new double[n]; double* f = new double[n];
  for (int k = 0; k < n; k++) {
    sg[k] = -40.0 + 80.0 * k / (n - 1);
    double sh = 1.0 / cosh(sg[k]);
    f[k] = tanh(xn_ + ln_ * sg[k]) * sh * sh;
  }
  double J = trapz(n, sg, f);
  delete[] sg; delete[] f;
  return J;
}

// least squares y = a0 + a1 x + a2 x^2 via 3x3 normal equations (Cramer's rule)
void lstsq_quadratic(int n, const double* x, const double* y, double* a)
{
  double S[5] = {0, 0, 0, 0, 0}, R[3] = {0, 0, 0};
  for (int i = 0; i < n; i++) {
    double p = 1.0;
    for (int k = 0; k < 5; k++) { S[k] += p; if (k < 3) R[k] += p * y[i]; p *= x[i]; }
  }
  double M[3][3] = {{S[0], S[1], S[2]}, {S[1], S[2], S[3]}, {S[2], S[3], S[4]}};
  double det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
             - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
             + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
  for (int c = 0; c < 3; c++) {
    double Mc[3][3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Mc[i][j] = (j == c) ? R[i] : M[i][j];
    double dc = Mc[0][0] * (Mc[1][1] * Mc[2][2] - Mc[1][2] * Mc[2][1])
              - Mc[0][1] * (Mc[1][0] * Mc[2][2] - Mc[1][2] * Mc[2][0])
              + Mc[0][2] * (Mc[1][0] * Mc[2][1] - Mc[1][1] * Mc[2][0]);
    a[c] = dc / det;
  }
}

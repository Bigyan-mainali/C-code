// ekhi_objectives.cc -- drivers for objectives A1-A5, B6-B10, C11-C15.
// Usage:  ./ekhi <objective> [key=value ...]     e.g.  ./ekhi b6 U0=2 d=1
// Output: CSV files in ./out/ and a summary on the terminal.
#include "ekhi.h"
#include <cstring>

// ------------------------------------------------------------------ driver settings (key=value)
double U0 = 2.0;      // U0 / v_Ae
double dde = 1.0;     // d / d_e
double bx = 1.0, by = 0.0;   // B0 direction (bx^2 + by^2 = 1)
int    N0 = 48;       // base Chebyshev resolution
int    Nmax = 400;    // cap on the resolution used by track()

void set_physical()
{
  double ct = cos(theta), st = sin(theta);
  qpar = pow(ct * bx + st * by, 2) / (ct * ct) / (U0 * U0);
  Ry = by * dde / U0;
}
double gamma_Omce(double Imc) { return kappa * cos(theta) * U0 / dde * Imc; }

void parse(int argc, char** argv)
{
  for (int a = 2; a < argc; a++) {
    char* eq = strchr(argv[a], '=');
    if (!eq) continue;
    *eq = 0; const char* k = argv[a]; double v = atof(eq + 1);
    if      (!strcmp(k, "U0"))    U0 = v;
    else if (!strcmp(k, "d"))     dde = v;
    else if (!strcmp(k, "bx"))    bx = v;
    else if (!strcmp(k, "by"))    by = v;
    else if (!strcmp(k, "N"))     N0 = (int)v;
    else if (!strcmp(k, "Nmax"))  Nmax = (int)v;
    else if (!strcmp(k, "eps"))   eps = v;
    else if (!strcmp(k, "ub"))    ub = v;
    else if (!strcmp(k, "xn"))    xn = v;
    else if (!strcmp(k, "ln"))    lnw = v;
    else if (!strcmp(k, "theta")) theta = v;
    else if (!strcmp(k, "q"))     qpar = v;
    else if (!strcmp(k, "Ry"))    Ry = v;
    else std::cerr << "unknown key " << k << "\n";
  }
}

// ------------------------------------------------------------------ tracking a mode in kappa
// Newton from 'guess' at a resolution suited to the expected Im c; falls back to a seed search.
// Returns 1 and the eigenvalue in c if a converged growing mode is found.
int track(double kap, cplx guess, cplx& c)
{
  kappa = kap;
  if (lnw > 1.0) {                                   // mapped form invalid: direct solver
    int N = 300; double* xg = new double[N + 1]; cplx* xi = new cplx[N + 1];
    c = guess;
    int it = solve_direct(N, shoot_X(), 80.0, c, xi, xg);
    delete[] xg; delete[] xi;
    return (it > 0 && c.imag() > 1e-3);
  }
  // resolution from the Bernstein-ellipse estimate, capped to keep the dense LU affordable
  // the resolution depends on the answer (Im c): iterate N <- N_needed(c) until it stops growing
  int N = N_needed(guess, 1e-9);
  if (N < N0) N = N0;
  if (N > Nmax) N = Nmax;
  c = guess;
  int conv = solve_mapped(N, c, 0);
  for (int pass = 0; pass < 4 && conv > 0; pass++) {
    int Nn = N_needed(c, 1e-9);
    if (Nn > Nmax) Nn = Nmax;
    if (Nn <= N) break;
    N = Nn; conv = solve_mapped(N, c, 0);
  }
  if (conv > 0 && c.imag() > 1e-3) {
    cplx c2 = c;                                     // convergence check at 1.5 N
    if (solve_mapped((3 * N) / 2, c2, 0) > 0 && std::abs(c2 - c) < 1e-7 * (1.0 + std::abs(c))) return 1;
  }
  // fallback: seed-grid search at the base resolution, then refine
  cplx roots[64];
  int nr = find_modes(N0, 8, 5, roots, 64);
  if (nr == 0) return 0;
  int best = 0;
  for (int k = 1; k < nr; k++) if (roots[k].imag() > roots[best].imag()) best = k;
  c = roots[best];
  if (solve_mapped(N, c, 0) < 0 || c.imag() <= 1e-3) return 0;
  cplx c2 = c;
  return (solve_mapped((3 * N) / 2, c2, 0) > 0 && std::abs(c2 - c) < 1e-7 * (1.0 + std::abs(c)));
}

// growth function f = kappa cos(theta) Im c; warm-started golden-section maximum on [a,b]
cplx last_c;
double fgrowth(double kap)
{
  cplx c;
  if (!track(kap, last_c, c)) return 0.0;
  last_c = c;
  return kap * cos(theta) * c.imag();
}
double golden_max(double a, double b, double& kmax)
{
  const double r = 0.5 * (sqrt(5.0) - 1.0);
  double x1 = b - r * (b - a), x2 = a + r * (b - a);
  double f1 = fgrowth(x1), f2 = fgrowth(x2);
  while (b - a > 1e-6) {
    if (f1 > f2) { b = x2; x2 = x1; f2 = f1; x1 = b - r * (b - a); f1 = fgrowth(x1); }
    else         { a = x1; x1 = x2; f1 = f2; x2 = a + r * (b - a); f2 = fgrowth(x2); }
  }
  kmax = 0.5 * (a + b);
  return fgrowth(kmax);
}

// kappa scan with continuation from the step-limit seed; returns number of points written
int scan(double k0, double k1, int nk, double* ks, cplx* cs, int* ok)
{
  kappa = k0;
  cplx guess = c_step();
  int fails = 0, any = 0;
  for (int i = 0; i < nk; i++) {
    ks[i] = k0 + (k1 - k0) * i / (nk - 1);
    if (any && fails >= 2) { ok[i] = 0; cs[i] = 0.0; continue; }   // past the cutoff: stop
    ok[i] = track(ks[i], guess, cs[i]);
    if (ok[i]) { guess = cs[i]; any = 1; fails = 0; } else if (any) fails++;
  }
  return nk;
}

// cutoff from a quadratic fit of Im c(kappa) through the last converged points with
// Im c >= max(0.005, 0.1 max Im c) (weaker modes are costly and least accurate)
double cutoff_fit(int nk, const double* ks, const cplx* cs, const int* ok)
{
  double imax = 0.0;
  for (int i = 0; i < nk; i++) if (ok[i] && cs[i].imag() > imax) imax = cs[i].imag();
  double thr = 0.1 * imax; if (thr < 0.005) thr = 0.005;
  double xs[6], ys[6]; int m = 0;
  for (int i = nk - 1; i >= 0 && m < 6; i--)
    if (ok[i] && cs[i].imag() >= thr) { xs[m] = ks[i]; ys[m] = cs[i].imag(); m++; }
  if (m < 3) return -1.0;
  double a[3];
  lstsq_quadratic(m, xs, ys, a);
  double kmaxfit = xs[0];
  if (fabs(a[2]) < 1e-14) return -a[0] / a[1];
  double disc = a[1] * a[1] - 4.0 * a[2] * a[0];
  if (disc < 0) return -1.0;
  double r1 = (-a[1] + sqrt(disc)) / (2.0 * a[2]), r2 = (-a[1] - sqrt(disc)) / (2.0 * a[2]);
  double best = -1.0;
  if (r1 > kmaxfit && (best < 0 || r1 < best)) best = r1;
  if (r2 > kmaxfit && (best < 0 || r2 < best)) best = r2;
  return best;
}

// peak of f = kappa cos(theta) Im c: golden-section refinement around the best scan point;
// falls back to the best scan point if the refinement loses the mode.
double peak(int nk, const double* ks, const cplx* cs, const int* ok, double& kmax)
{
  int ib = -1;
  for (int j = 0; j < nk; j++)
    if (ok[j] && (ib < 0 || ks[j] * cs[j].imag() > ks[ib] * cs[ib].imag())) ib = j;
  if (ib < 0) { kmax = 0.0; return 0.0; }
  double fscan = ks[ib] * cos(theta) * cs[ib].imag();
  last_c = cs[ib];
  double f = golden_max(ks[ib > 0 ? ib - 1 : 0], ks[ib < nk - 1 ? ib + 1 : ib], kmax);
  if (f < fscan) { kmax = ks[ib]; f = fscan; }
  return f;
}

// ================================================================== A. numerical methods
void obj_a1()
{
  std::ofstream f("out/a1_michalke.csv");
  f << "kappa,Re_c,Im_c,kappa_Im_c\n";
  reset_parameters();
  int nk = 48; double ks[48]; cplx cs[48]; int ok[48];
  scan(0.05, 0.99, nk, ks, cs, ok);
  for (int i = 0; i < nk; i++) if (ok[i]) f << ks[i] << "," << cs[i].real() << "," << cs[i].imag() << "," << ks[i] * cs[i].imag() << "\n";
  last_c = cplx(0, 0.4);
  double kmax, fmax = golden_max(0.3, 0.6, kmax);
  double kc = cutoff_fit(nk, ks, cs, ok);
  std::cout << std::setprecision(6) << "A1 Michalke: max kappa Im c = " << fmax << " at kappa = " << kmax
            << "   (reference 0.1897 at 0.4446)\n";
  std::cout << "A1 neutral mode: fitted kappa_c = " << kc << "   (reference 1)\n";

  // step limit: kappa -> 0 at fixed Ry/kappa, ln = 1 (density width = d)
  std::ofstream g("out/a1_steplimit.csv");
  g << "case,kappa,Re_c,Im_c,Re_cstep,Im_cstep,err\n";
  for (int cs_ = 0; cs_ < 2; cs_++) {
    reset_parameters();
    double Ry_over_k = 0.0;
    if (cs_ == 0) { qpar = 0.25; }
    else { qpar = 0.125; eps = 0.4; ub = -0.5; Ry_over_k = 0.8; }
    double kap[6] = {0.16, 0.08, 0.04, 0.02, 0.01, 0.005}, err[6];
    for (int i = 0; i < 6; i++) {
      kappa = kap[i]; Ry = Ry_over_k * kap[i];
      cplx cst = c_step(), c;
      track(kap[i], cst, c);
      err[i] = std::abs(c - cst);
      g << cs_ << "," << kap[i] << "," << c.real() << "," << c.imag() << "," << cst.real() << "," << cst.imag() << "," << err[i] << "\n";
    }
    double p = log(err[4] / err[5]) / log(kap[4] / kap[5]);
    std::cout << "A1 step limit case " << cs_ << ": slope of log err vs log kappa (last pair) = " << p << "   (expect 1)\n";
  }
}

void obj_a2()
{
  std::ofstream f("out/a2_convergence.csv");
  f << "case,solver,N,err,rho_pred\n";
  for (int cs_ = 0; cs_ < 2; cs_++) {
    reset_parameters();
    if (cs_ == 0) { qpar = 0.25; kappa = 0.4; } else { kappa = 0.97; }
    cplx cref = (cs_ == 0) ? cplx(0, 0.4) : cplx(0, 0.02);
    int Nref = (cs_ == 0) ? 256 : 1024;
    solve_mapped(Nref, cref, 0);
    cplx w = cref + std::sqrt(cref * cref - 1.0); if (std::abs(w) < 1) w = cref - std::sqrt(cref * cref - 1.0);
    std::cout << "A2 case " << cs_ << ": c_ref = " << cref << ", predicted N(1e-6) = " << N_needed(cref, 1e-6) << "\n";
    int Ns[12] = {8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384};
    for (int k = 0; k < 12; k++) {
      cplx c = cref;
      int it = solve_mapped(Ns[k], c, 0);
      double e = (it > 0) ? std::abs(c - cref) / std::abs(cref) : -1.0;
      f << cs_ << ",mapped," << Ns[k] << "," << e << "," << std::abs(w) << "\n";
      if (Ns[k] <= 256) {
        double* xg = new double[Ns[k] + 1]; cplx* xi = new cplx[Ns[k] + 1]; cplx cd = cref;
        int id = solve_direct(Ns[k], 30.0, 80.0, cd, xi, xg);
        f << cs_ << ",direct," << Ns[k] << "," << ((id > 0) ? std::abs(cd - cref) / std::abs(cref) : -1.0) << "," << std::abs(w) << "\n";
        delete[] xg; delete[] xi;
      }
    }
  }
  std::cout << "A2 written to out/a2_convergence.csv (err = -1 marks no convergence)\n";
}

void obj_a3()
{
  std::ofstream f("out/a3_compare.csv");
  f << "case,kappa,method,Re_c,Im_c,err,cost\n";
  for (int cs_ = 0; cs_ < 3; cs_++) {
    double kl[3] = {0.1, 0.4, 0.9};
    for (int ik = 0; ik < 3; ik++) {
      reset_parameters();
      if (cs_ == 1) qpar = 0.25;
      if (cs_ == 2) { qpar = 0.125; eps = 0.4; Ry = 0.3536; ub = -0.5; }
      // reference by continuation in kappa from the step-limit seed
      int nk = 12; double ks[12]; cplx cs[12]; int ok[12];
      scan(0.05, kl[ik], nk, ks, cs, ok);
      kappa = kl[ik];
      cplx cref = cs[nk - 1]; int okr = ok[nk - 1];
      if (!okr) { f << cs_ << "," << kl[ik] << ",none,,,,\n"; continue; }
      cplx guess = cref * cplx(1.02, 0.0) + cplx(0.01, -0.01);    // perturbed initial guess
      // mapped
      cplx c = guess; int N = 64; int it = solve_mapped(N, c, 0);
      f << cs_ << "," << kl[ik] << ",mapped," << c.real() << "," << c.imag() << "," << std::abs(c - cref)
        << "," << it * pow(N + 2.0, 3) / 3.0 << "\n";
      // direct
      int Nd = 200; double* xg = new double[Nd + 1]; cplx* xi = new cplx[Nd + 1]; c = guess;
      it = solve_direct(Nd, shoot_X(), 80.0, c, xi, xg);
      f << cs_ << "," << kl[ik] << ",direct," << c.real() << "," << c.imag() << "," << std::abs(c - cref)
        << "," << it * pow(Nd + 2.0, 3) / 3.0 << "\n";
      delete[] xg; delete[] xi;
      // shooting (cost = function evaluations x 2 complex ODEs)
      int nfev = 0; c = guess;
      it = shoot_secant(c, shoot_X(), 60, 1e-12, nfev);
      f << cs_ << "," << kl[ik] << ",shooting," << c.real() << "," << c.imag() << "," << std::abs(c - cref)
        << "," << nfev << "\n";
    }
  }
  std::cout << "A3 written to out/a3_compare.csv (cost: flops of LU for collocation, RHS evaluations for shooting)\n";
}

void obj_a4()
{
  std::ofstream f("out/a4_spurious.csv");
  f << "Re_c,Im_c,persists_2N,in_semicircle,shooting_confirms,class\n";
  reset_parameters(); qpar = 0.25; kappa = 0.4;
  int N = 48, n = N + 1, n2 = 2 * N + 1;
  double* s = new double[n]; double** L0 = new_rmat(n, n); double** L1 = new_rmat(n, n); double** L2 = new_rmat(n, n);
  double* s2 = new double[n2]; double** M0 = new_rmat(n2, n2); double** M1 = new_rmat(n2, n2); double** M2 = new_rmat(n2, n2);
  build_mapped(N, s, L0, L1, L2); build_mapped(2 * N, s2, M0, M1, M2);
  cplx* phi = new cplx[n2];
  cplx roots[400]; int nr = 0;
  for (int a = 0; a < 20; a++) for (int b = 0; b < 12; b++) {
    cplx c(-1.2 + 2.4 * (a + 0.5) / 20, -0.1 + 1.0 * (b + 0.5) / 12);
    if (newton_qep(n, L0, L1, L2, c, phi, 60, 1e-12) < 0 || std::abs(c) > 3.0) continue;
    int dup = 0; for (int k = 0; k < nr; k++) if (std::abs(roots[k] - c) < 1e-7) dup = 1;
    if (!dup && nr < 400) roots[nr++] = c;
  }
  double R2 = semicircle_R2();
  for (int k = 0; k < nr; k++) {
    cplx c = roots[k], c2 = c, cs = c; int nfev = 0;
    int pers = (newton_qep(n2, M0, M1, M2, c2, phi, 60, 1e-12) > 0 && std::abs(c2 - c) < 1e-6);
    int semi = (c.real() * c.real() + c.imag() * c.imag() <= R2 + 1e-9);
    int shoot = (c.imag() > 1e-3) && (shoot_secant(cs, shoot_X(), 40, 1e-12, nfev) > 0) && std::abs(cs - c) < 1e-6;
    const char* cls = (fabs(c.imag()) <= 1e-3 && fabs(c.real()) < 1.0 + sqrt(qpar)) ? "continuum"
                    : (!pers ? "drifting"
                    : (shoot ? "physical"
                    : (c.imag() < -1e-3 ? "damped(conjugate)" : "unconfirmed")));
    f << c.real() << "," << c.imag() << "," << pers << "," << semi << "," << shoot << "," << cls << "\n";
  }
  std::cout << "A4: " << nr << " distinct Newton roots from a 20x12 seed grid at N=" << N
            << "; classification in out/a4_spurious.csv\n";
  delete[] phi; delete[] s; delete[] s2;
  del_rmat(L0, n); del_rmat(L1, n); del_rmat(L2, n); del_rmat(M0, n2); del_rmat(M1, n2); del_rmat(M2, n2);
}

void obj_a5()
{
  std::ofstream f("out/a5_truncation.csv");
  f << "X,Re_c,Im_c,err\n";
  reset_parameters(); qpar = 0.25; kappa = 0.4;
  cplx cref(0, 0.4); solve_mapped(128, cref, 0);
  int N = 300; double* xg = new double[N + 1]; cplx* xi = new cplx[N + 1];
  for (double X = 2.0; X <= 20.0; X += 1.0) {
    cplx c = cref;
    int it = solve_direct(N, X, 80.0, c, xi, xg);
    f << X << "," << c.real() << "," << c.imag() << "," << ((it > 0) ? std::abs(c - cref) : -1.0) << "\n";
  }
  delete[] xg; delete[] xi;
  std::cout << "A5 written to out/a5_truncation.csv (mapped reference has no truncation)\n";
}

// ================================================================== B. EM EKHI
void obj_b6()
{
  std::ofstream f("out/b6_growth.csv");
  f << "U0_vAe,kd_e,gamma_Omce,Re_omega_shift_Omce\n";
  std::cout << "B6  U0/vAe   gamma_max/Omce   k_max d_e   k_c d_e\n";
  double U0s[5] = {1.25, 1.5, 2.0, 3.0, 5.0};
  for (int u = 0; u < 5; u++) {
    reset_parameters(); U0 = U0s[u]; set_physical();
    int nk = 60; double ks[60]; cplx cs[60]; int ok[60];
    scan(0.02, 1.2, nk, ks, cs, ok);
    for (int i = 0; i < nk; i++) {
      kappa = ks[i];
      f << U0 << "," << ks[i] / dde << "," << (ok[i] ? gamma_Omce(cs[i].imag()) : 0.0) << ","
        << (ok[i] ? kappa * U0 / dde * cs[i].real() : 0.0) << "\n";
    }
    double kmax, fmax = peak(nk, ks, cs, ok, kmax);
    double kc = cutoff_fit(nk, ks, cs, ok);
    std::cout << std::setw(8) << U0 << std::setw(16) << fmax * U0 / dde << std::setw(12) << kmax / dde
              << std::setw(10) << kc / dde << "\n";
  }
}

void obj_b7()
{
  std::ofstream f("out/b7_FK.csv");
  f << "q,F,K,Kc\n";
  double qs[8] = {0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8};
  for (int i = 0; i < 8; i++) {
    reset_parameters(); qpar = qs[i];
    int nk = 50; double ks[50]; cplx cs[50]; int ok[50];
    scan(0.02, 1.1, nk, ks, cs, ok);
    double K, F = peak(nk, ks, cs, ok, K);
    double Kc = cutoff_fit(nk, ks, cs, ok);
    f << qs[i] << "," << F << "," << K << "," << Kc << "\n";
    std::cout << "B7 q=" << qs[i] << "  F=gamma_max d/U0=" << F << "  K=k_max d=" << K << "  Kc=k_c d=" << Kc << "\n";
  }
  std::cout << "B7: physical values for any d/d_e: gamma_max/Omce = (U0/vAe)(d_e/d) F(q), k_max d_e = K(q) d_e/d\n";
}

void obj_b8()
{
  std::ofstream f("out/b8_threshold.csv");
  f << "one_minus_q,kappa_c,fmax\n";
  double om[6] = {0.3, 0.1, 0.03, 0.01, 0.003, 0.001};
  double lk[6], lf[6];
  for (int i = 0; i < 6; i++) {
    reset_parameters(); qpar = 1.0 - om[i];
    int nk = 40; double ks[40]; cplx cs[40]; int ok[40];
    scan(0.1 * om[i], 1.6 * om[i], nk, ks, cs, ok);
    double kmax, fmax = peak(nk, ks, cs, ok, kmax);
    double kc = cutoff_fit(nk, ks, cs, ok);
    f << om[i] << "," << kc << "," << fmax << "\n";
    lk[i] = (kc > 0) ? log(kc) : NAN; lf[i] = (fmax > 0) ? log(fmax) : NAN;
    std::cout << "B8 1-q=" << om[i] << "  kappa_c=" << kc << "  fmax=" << fmax << "\n";
  }
  int i1 = -1, i2 = -1;                                     // last two valid points
  for (int i = 0; i < 6; i++) if (std::isfinite(lk[i]) && std::isfinite(lf[i])) { i1 = i2; i2 = i; }
  if (i1 >= 0)
    std::cout << "B8 exponents (points " << om[i1] << ", " << om[i2] << "): kappa_c ~ (1-q)^"
              << (lk[i1] - lk[i2]) / log(om[i1] / om[i2]) << ", fmax ~ (1-q)^"
              << (lf[i1] - lf[i2]) / log(om[i1] / om[i2]) << "\n";
}

void obj_b9()
{
  std::ofstream f("out/b9_oblique.csv");
  f << "by_over_bx,U0_vAe,theta,kappa_max,gamma_d_over_U0\n";
  double ratios[4] = {0.0, 0.25, 1.0, 4.0}, U0s[2] = {0.8, 2.0};
  for (int r = 0; r < 4; r++) for (int u = 0; u < 2; u++) {
    double best = 0, bth = 0;
    for (int it = 0; it < 19; it++) {
      reset_parameters();
      double nb = sqrt(1.0 + ratios[r] * ratios[r]);
      bx = 1.0 / nb; by = ratios[r] / nb; U0 = U0s[u];
      theta = -1.5 + 3.0 * it / 18.0;                   // |theta| < 86 deg
      set_physical();
      if (qpar >= 1.0) { f << ratios[r] << "," << U0 << "," << theta << ",,0\n"; continue; }
      int nk = 20; double ks[20]; cplx cs[20]; int ok[20];
      scan(0.02, 1.0, nk, ks, cs, ok);
      double km, val = peak(nk, ks, cs, ok, km);
      f << ratios[r] << "," << U0 << "," << theta << "," << km << "," << val << "\n";
      if (val > best) { best = val; bth = theta; }
    }
    double nb = sqrt(1.0 + ratios[r] * ratios[r]);
    std::cout << "B9 by/bx=" << ratios[r] << " U0/vAe=" << U0s[u] << ": max gamma d/U0=" << best
              << " at theta=" << bth << "   prediction at theta*: 0.1897*|by| = " << 0.1897 * ratios[r] / nb << "\n";
  }
}

void obj_b10()
{
  reset_parameters(); set_physical();
  int nk = 40; double ks[40]; cplx cs[40]; int ok[40];
  scan(0.02, 1.0, nk, ks, cs, ok);
  double kmax; peak(nk, ks, cs, ok, kmax);
  cplx c; track(kmax, last_c, c); kappa = kmax;
  int N = 96, n = N + 1;
  double* s = new double[n]; double** L0 = new_rmat(n, n); double** L1 = new_rmat(n, n); double** L2 = new_rmat(n, n);
  build_mapped(N, s, L0, L1, L2);
  cplx* phi = new cplx[n];
  newton_qep(n, L0, L1, L2, c, phi, 60, 1e-12);
  int nx = 4001; double X = shoot_X();
  double* x = new double[nx]; cplx* xi = new cplx[nx]; cplx* dxi = new cplx[nx];
  reconstruct_xi(N, s, phi, nx, X, x, xi, dxi);
  std::ofstream f("out/b10_eigenfunction.csv");
  f << "x,abs_xi,Re_xi,Im_xi,Re_dvz,Im_dvz,Re_dBz,Im_dBz,Re_dn,Im_dn\n";
  for (int k = 0; k < nx; k += 4) {
    cplx W = tanh(x[k]) - c;
    cplx dvz = II * W * xi[k];          // delta v_z / (kx U0)
    cplx dBz = II * xi[k];              // delta B_z / (k.B0)
    cplx dn = -dnu_x(x[k]) * xi[k];     // delta n / nbar (xi in units of d)
    f << x[k] << "," << std::abs(xi[k]) << "," << xi[k].real() << "," << xi[k].imag() << ","
      << dvz.real() << "," << dvz.imag() << "," << dBz.real() << "," << dBz.imag() << ","
      << dn.real() << "," << dn.imag() << "\n";
  }
  double w = rms_width(nx, x, xi), res = identity_residual(nx, x, xi, dxi, c);
  double Bref = (by != 0.0) ? by : 1.0;
  double S = (1.0 + fabs(eps)) / Bref / 1.0 * fabs(ub * U0 * w * dde + U0 * dde * log(cosh(w)));
  std::cout << "B10 kappa_max=" << kmax << " c=" << c << "  w_rms/d=" << w << "  w_rms k=" << w * kmax
            << "  identity residual=" << res << "  self-field S(w_rms)=" << S << "\n";
  delete[] s; delete[] phi; delete[] x; delete[] xi; delete[] dxi;
  del_rmat(L0, n); del_rmat(L1, n); del_rmat(L2, n);
}

// ================================================================== C. EKHI with ERTI
// helper: f_max over kappa for the current parameters
double fmax_now(double& kmax)
{
  int nk = 30; double ks[30]; cplx cs[30]; int ok[30];
  scan(0.02, 1.2, nk, ks, cs, ok);
  return peak(nk, ks, cs, ok, kmax);
}

// first-order prediction: eigenfunction of the base problem (Ry = 0) at fixed kappa, perturbation dG
cplx first_order(double kap, int which)
{
  double Ry_save = Ry, M_save = Mach; char cl_save = closure;
  if (which == 0) Ry = 0.0; else { closure = 'P'; }
  kappa = kap;
  cplx c0 = c_step(); track(kap, c0, c0);
  int N = 96, n = N + 1;
  double* s = new double[n]; double** L0 = new_rmat(n, n); double** L1 = new_rmat(n, n); double** L2 = new_rmat(n, n);
  build_mapped(N, s, L0, L1, L2);
  cplx* phi = new cplx[n];
  newton_qep(n, L0, L1, L2, c0, phi, 60, 1e-12);
  int nx = 8001; double X = shoot_X();
  double* x = new double[nx]; cplx* xi = new cplx[nx]; cplx* dxi = new cplx[nx]; double* dG = new double[nx];
  reconstruct_xi(N, s, phi, nx, X, x, xi, dxi);
  Ry = Ry_save; closure = cl_save; Mach = M_save;
  for (int k = 0; k < nx; k++) {
    if (which == 0) dG[k] = Ry * (ub + tanh(x[k])) * dnu_x(x[k]) / cos2th();          // ERTI drive
    else dG[k] = dnu_x(x[k]) * dnu_x(x[k]) / (Gam * Mach * Mach * nu_x(x[k]) * cos2th()); // closure T
  }
  cplx dc = pert_dc(nx, x, xi, dxi, c0, dG);
  delete[] s; delete[] phi; delete[] x; delete[] xi; delete[] dxi; delete[] dG;
  del_rmat(L0, n); del_rmat(L1, n); del_rmat(L2, n);
  return dc;
}

void base_c11() { reset_parameters(); qpar = 0.125; eps = 0.4; Ry = 0.3536; }

void obj_c11()
{
  std::ofstream f("out/c11_drift.csv");
  f << "ub,fmax,kmax,dImc_first_order_at_k0\n";
  base_c11(); double Ry0 = Ry; Ry = 0.0;
  double k0; double f0 = fmax_now(k0);
  std::cout << "C11 base (Ry=0): fmax=" << f0 << " at kappa=" << k0 << "\n";
  for (int i = 0; i <= 8; i++) {
    base_c11(); Ry = Ry0; ub = -2.0 + 0.5 * i;
    double km, fm = fmax_now(km);
    cplx dc = first_order(k0, 0);
    f << ub << "," << fm << "," << km << "," << dc.imag() << "\n";
    std::cout << "C11 ub=" << ub << " fmax=" << fm << " (kmax=" << km << ")  first-order dIm c at k0: " << dc.imag()
              << "  step sign rule eps*Ry*ub<0: " << (eps * Ry * ub < 0 ? "destab" : "stab") << "\n";
  }
}

void obj_c12()
{
  std::ofstream f("out/c12_offset.csv");
  f << "xn,J,M,dfmax,dImc_first_order\n";
  for (int i = 0; i <= 8; i++) {
    base_c11(); ub = 0.0; xn = -2.0 + 0.5 * i; lnw = 0.5;
    double Ry0 = Ry; Ry = 0.0;
    double k0, f0 = fmax_now(k0);
    Ry = Ry0;
    double k1, f1 = fmax_now(k1);
    double J = drive_J(xn, lnw), M = Ry * eps * (2.0 * ub + J);
    cplx dc = first_order(k0, 0);
    f << xn << "," << J << "," << M << "," << f1 - f0 << "," << dc.imag() << "\n";
    std::cout << "C12 xn=" << xn << " J=" << J << " M=" << M << " dfmax=" << f1 - f0 << " first-order dIm c=" << dc.imag() << "\n";
  }
}

void obj_c13()
{
  std::ofstream f("out/c13_width.csv");
  f << "ln,solver,dfmax\n";
  double lns[7] = {0.1, 0.2, 1.0 / 3.0, 0.5, 1.0, 2.0, 4.0};
  for (int i = 0; i < 7; i++) {
    base_c11(); ub = -0.5; lnw = lns[i];
    double Ry0 = Ry; Ry = 0.0;
    double k0, f0 = fmax_now(k0);
    Ry = Ry0;
    double k1, f1 = fmax_now(k1);
    f << lnw << "," << (lnw > 1.0 ? "direct" : "mapped") << "," << f1 - f0 << "\n";
    std::cout << "C13 ln=" << lnw << " (" << (lnw > 1.0 ? "direct" : "mapped") << ") dfmax=" << f1 - f0 << "\n";
  }
  base_c11(); ub = -0.5; kappa = 0.4;
  std::cout << "C13 step-limit ERTI term in (Im c)^2 at kappa=0.4: " << -eps * Ry * ub / (kappa * cos2th()) << "\n";
}

void obj_c14()
{
  std::ofstream f("out/c14_configs.csv");
  f << "config,fmax,kmax\n";
  const char* names[3] = {"full", "no_ERTI_drive(Ry=0)", "no_gradient(eps=0)"};
  for (int k = 0; k < 3; k++) {
    base_c11(); ub = -0.5;
    if (k == 1) Ry = 0.0;
    if (k == 2) eps = 0.0;
    double km, fm = fmax_now(km);
    f << names[k] << "," << fm << "," << km << "\n";
    std::cout << "C14 " << names[k] << ": fmax=" << fm << " at kappa=" << km << "\n";
  }
  std::ofstream g("out/c14_pure_erti.csv");
  g << "khat,qhat,sigma_hat,gamma_hat\n";
  double qh[3] = {0.0, 0.1, 0.5};
  for (int iq = 0; iq < 3; iq++)
    for (int i = 0; i < 30; i++) {
      double kh = 0.05 * pow(200.0, i / 29.0), sg;      // 0.05 ... 10
      int un = solve_pure_erti(48, kh, qh[iq] * kh * kh, 0.4, -1.0, sg);  // qhat ~ (k.vA)^2: scales with k^2
      g << kh << "," << qh[iq] << "," << (un ? sg : 0.0) << "," << (un ? sqrt(-sg) : 0.0) << "\n";
    }
  std::cout << "C14 pure ERTI (U0=0, eps=0.4, a_z eps<0): out/c14_pure_erti.csv; gamma in sqrt(|a_z|/L_n)\n";
}

void obj_c15()
{
  std::ofstream f("out/c15_closure.csv");
  f << "Minv2,fmax_P,fmax_T,dImc_first_order_T\n";
  base_c11(); ub = -0.5;
  double kP, fP = fmax_now(kP);
  for (int i = 0; i <= 8; i++) {
    base_c11(); ub = -0.5; closure = 'T';
    double minv2 = 0.25 * i;
    Mach = (minv2 > 0) ? 1.0 / sqrt(minv2) : 1e300;
    double kT, fT = fmax_now(kT);
    cplx dc = (minv2 > 0) ? first_order(kP, 1) : cplx(0, 0);
    f << minv2 << "," << fP << "," << fT << "," << dc.imag() << "\n";
    std::cout << "C15 M^-2=" << minv2 << " fmax(P)=" << fP << " fmax(T)=" << fT << " first-order dIm c(T)=" << dc.imag() << "\n";
  }
}

// ================================================================== main
int main(int argc, char** argv)
{
  if (argc < 2) {
    std::cout << "usage: ./ekhi a1|a2|a3|a4|a5|b6|b7|b8|b9|b10|c11|c12|c13|c14|c15 [key=value ...]\n";
    return 0;
  }
  int rc = system("mkdir -p out"); (void)rc;
  reset_parameters();
  parse(argc, argv);
  std::cout << std::setprecision(6);
  const char* o = argv[1];
  if      (!strcmp(o, "a1"))  obj_a1();
  else if (!strcmp(o, "a2"))  obj_a2();
  else if (!strcmp(o, "a3"))  obj_a3();
  else if (!strcmp(o, "a4"))  obj_a4();
  else if (!strcmp(o, "a5"))  obj_a5();
  else if (!strcmp(o, "b6"))  obj_b6();
  else if (!strcmp(o, "b7"))  obj_b7();
  else if (!strcmp(o, "b8"))  obj_b8();
  else if (!strcmp(o, "b9"))  obj_b9();
  else if (!strcmp(o, "b10")) obj_b10();
  else if (!strcmp(o, "c11")) obj_c11();
  else if (!strcmp(o, "c12")) obj_c12();
  else if (!strcmp(o, "c13")) obj_c13();
  else if (!strcmp(o, "c14")) obj_c14();
  else if (!strcmp(o, "c15")) obj_c15();
  else std::cout << "unknown objective " << o << "\n";
  return 0;
}

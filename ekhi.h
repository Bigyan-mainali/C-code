// ekhi.h -- declarations for the EKHI/ERTI eigenvalue code.
// Procedural C++ in the style of Florinski's manual: functions, global parameters,
// new/delete arrays. Standard headers only (iostream, iomanip, fstream, cmath, cstdlib, complex).
// No external libraries: the linear solver, ODE integrator and root finders are written here.
#ifndef EKHI_H
#define EKHI_H

#include <iostream>
#include <iomanip>
#include <fstream>
#include <cmath>
#include <cstdlib>
#include <complex>

typedef std::complex<double> cplx;
const cplx II(0.0, 1.0);
const double PI = 3.14159265358979323846;

// ------------------------------------------------------------------ model parameters (global)
// Dimensionless eigenvalue problem (x = z/d):
//   [P xi']' - kappa^2 P xi + G xi = 0,   P = nu (tanh x - c)^2 - q,   G = g nu_x / cos^2(theta)
extern double kappa;   // k d
extern double theta;   // angle of k from x
extern double qpar;    // (k.B0)^2 / (4 pi m nbar kx^2 U0^2)
extern double eps;     // density contrast
extern double xn;      // density-layer offset z_n/d
extern double lnw;     // density-layer width L_n/d
extern double Ry;      // Omega_cy d / U0
extern double ub;      // U_b / U0
extern char   closure; // 'P' or 'T'
extern double Mach;    // U0 / c_se (closure T)
extern double Gam;     // adiabatic index (closure T)
void reset_parameters();

// ------------------------------------------------------------------ profiles
double cos2th();
double nu_x(double x);        // n0/nbar
double dnu_x(double x);       // d nu / dx
double g_x(double x);         // a_z d / U0^2
double G_x(double x);         // g nu_x / cos^2 theta
double nu_s(double s);        // nu as a function of s = tanh x
double dnu_s(double s);       // d nu / ds  (= nu_x / (1-s^2)); requires lnw <= 1 at s = +-1
double g_s(double s);         // g as a function of s
cplx   P_x(double x, cplx c); // nu (tanh x - c)^2 - q

// ------------------------------------------------------------------ arrays
double** new_rmat(int n, int m);
void     del_rmat(double** A, int n);
cplx**   new_cmat(int n, int m);
void     del_cmat(cplx** A, int n);

// ------------------------------------------------------------------ Chebyshev
void   cheb(int N, double* s, double** D);              // points and differentiation matrix
void   matmul(double** A, double** B, double** C, int n); // C = A B (n x n)
cplx   bary(int N, const double* s, const cplx* f, double t); // barycentric interpolation

// ------------------------------------------------------------------ complex linear algebra
int  lu_decomp(cplx** A, int n, int* piv);              // in place, partial pivoting; returns 0 if ok
void lu_solve(cplx** LU, int n, const int* piv, cplx* b); // solves in place

// ------------------------------------------------------------------ quadratic eigenproblem
// L(c) = L0 + c L1 + c^2 L2 (real matrices, size n = N+1)
void build_mapped(int N, double* s, double** L0, double** L1, double** L2);
void build_direct(int N, double X, double hfac, double* x, double** L0, double** L1, double** L2,
                  double** Dx);
// Newton iteration for L(c) phi = 0 with normalization phi[m] = 1.
// On entry c is the initial guess; phi may be null (then one inverse-iteration step seeds it).
// Returns number of iterations (>0) if converged, -1 otherwise.
int newton_qep(int n, double** L0, double** L1, double** L2, cplx& c, cplx* phi, int maxit, double tol);

// ------------------------------------------------------------------ shooting
cplx shoot_mismatch(cplx c, double X, double xm, int& nfev);
int  shoot_secant(cplx& c, double X, int maxit, double tol, int& nfev);
double shoot_X();

// ------------------------------------------------------------------ high-level solves
cplx c_step();                                   // step-limit eigenvalue (seed)
int  solve_mapped(int N, cplx& c, cplx* phi);    // mapped Newton, returns iterations or -1
int  solve_mapped_checked(int N, cplx& c, double rtol); // agrees at N, 1.5N, 2N ? 1 : 0
int  solve_direct(int N, double X, double hfac, cplx& c, cplx* xi, double* xgrid);
int  N_needed(cplx c, double tol);               // Bernstein-ellipse estimate
double semicircle_R2();                          // right-hand side of the semicircle bound
int  find_modes(int N, int nr, int ni, cplx* roots, int maxroots); // seed-grid search

// ------------------------------------------------------------------ eigenfunctions
// Reconstruct xi(x) on a uniform x grid from the mapped solution phi(s).
void reconstruct_xi(int N, const double* s, const cplx* phi, int nx, double X, double* x,
                    cplx* xi, cplx* dxi);
double identity_residual(int nx, const double* x, const cplx* xi, const cplx* dxi, cplx c);
double rms_width(int nx, const double* x, const cplx* xi);
cplx   pert_dc(int nx, const double* x, const cplx* xi, const cplx* dxi, cplx c, const double* dG);

// ------------------------------------------------------------------ pure ERTI (U0 = 0)
int solve_pure_erti(int N, double khat, double qhat, double epsn, double asign, double& sigma);

// ------------------------------------------------------------------ utilities
double trapz(int n, const double* x, const double* f);
double drive_J(double xn_, double ln_);          // int tanh(xn + ln s) sech^2 s ds
void   lstsq_quadratic(int n, const double* x, const double* y, double* a); // y = a0 + a1 x + a2 x^2

#endif

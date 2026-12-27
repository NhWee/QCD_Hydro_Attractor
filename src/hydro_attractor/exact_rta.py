"""Exact 0+1D Bjorken conformal RTA Boltzmann integral equation, DNMR 2nd-order hydro,
anisotropic hydrodynamics (aHydro), and exact hydrodynamic attractor curves.

Conventions:
  - Massless conformal Maxwell-Boltzmann gas: eps(T) = (3 / pi^2) * nu_eff * T^4 (in natural units).
  - Shear viscosity to entropy ratio: eta/s = (1/5) * T * tau_R  <=>  tau_R(tau) = 5 * (eta/s) / T(tau).
  - Universal scaling variables:
      w       = tau / tau_R(tau) = tau * T(tau) / (5 * eta/s)
      w_tilde = tau * T(tau) / (4 * pi * eta/s) = (5 / (4 * pi)) * w
  - Pressure anisotropy:
      P_L / eps = 1/3 - pi / eps,   P_T / eps = 1/3 + pi / (2 * eps)
      A_P       = (P_T - P_L) / eps = (3/2) * (pi / eps)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp


def H_energy(y: float | np.ndarray) -> np.ndarray:
    """Exact FRS energy-density anisotropy function H(y) = (1/2) int_{-1}^1 du / (1 + (y-1)u^2)^2.
    y = 1 + xi > 0: y > 1 oblate (P_L < P_T), y < 1 prolate (P_L > P_T), y = 1 isotropic (H(1)=1)."""
    y_arr = np.asarray(y, dtype=np.float64)
    out = np.empty_like(y_arr, dtype=np.float64)
    eps = 1e-6

    m_gt = y_arr > 1.0 + eps
    m_lt = y_arr < 1.0 - eps
    m_eq = (~m_gt) & (~m_lt)

    if np.any(m_gt):
        s = np.sqrt(y_arr[m_gt] - 1.0)
        out[m_gt] = 0.5 * (1.0 / y_arr[m_gt] + np.arctan(s) / s)
    if np.any(m_lt):
        s = np.sqrt(1.0 - y_arr[m_lt])
        out[m_lt] = 0.5 * (1.0 / y_arr[m_lt] + np.arctanh(s) / s)
    if np.any(m_eq):
        d = y_arr[m_eq] - 1.0
        out[m_eq] = 1.0 - (2.0 / 3.0) * d + (3.0 / 5.0) * d**2
    return out


def H_longitudinal(y: float | np.ndarray) -> np.ndarray:
    """Exact FRS longitudinal pressure function H_L(y) = (3/2) int_{-1}^1 u^2 du / (1 + (y-1)u^2)^2.
    Normalized so H_L(1) = 1 and P_L / eps = (1/3) * H_L(y) / H(y)."""
    y_arr = np.asarray(y, dtype=np.float64)
    out = np.empty_like(y_arr, dtype=np.float64)
    eps = 1e-5

    m_gt = y_arr > 1.0 + eps
    m_lt = y_arr < 1.0 - eps
    m_eq = (~m_gt) & (~m_lt)

    if np.any(m_gt):
        xi = y_arr[m_gt] - 1.0
        s = np.sqrt(xi)
        out[m_gt] = (1.5 / xi) * (np.arctan(s) / s - 1.0 / y_arr[m_gt])
    if np.any(m_lt):
        xi = y_arr[m_lt] - 1.0  # negative
        s = np.sqrt(-xi)
        out[m_lt] = (1.5 / xi) * (np.arctanh(s) / s - 1.0 / y_arr[m_lt])
    if np.any(m_eq):
        d = y_arr[m_eq] - 1.0
        out[m_eq] = 1.0 - 1.2 * d + (9.0 / 7.0) * d**2
    return out


def H_transverse(y: float | np.ndarray) -> np.ndarray:
    """Exact FRS transverse pressure function H_T(y) satisfying (1/3) H_L + (2/3) H_T = H."""
    return 1.5 * H_energy(y) - 0.5 * H_longitudinal(y)


@dataclass
class BjorkenTrajectory:
    tau: np.ndarray        # proper time [fm/c]
    T: np.ndarray          # Landau-matched temperature [GeV]
    PL_over_eps: np.ndarray
    PT_over_eps: np.ndarray
    PL_over_PT: np.ndarray
    w: np.ndarray          # tau / tau_R(tau)
    w_tilde: np.ndarray    # tau * T(tau) / (4 pi eta/s)
    eta_over_s: float
    xi0: float
    label: str = ""


HBAR_C = 0.1973269804  # GeV * fm


def solve_exact_conformal_rta(
    tau0: float = 0.1,
    tau_max: float = 40.0,
    T0: float = 0.60,
    xi0: float = 10.0,
    eta_over_s: float = 1.0 / (4.0 * math.pi),
    n_grid: int = 260,
    tol: float = 1e-10,
    max_iter: int = 120,
    label: str = "",
) -> BjorkenTrajectory:
    """Solve the exact FRS nonlinear Volterra integral equation for 0+1D Bjorken conformal RTA.

    Units: tau in fm/c, T in GeV. Dimensionless tau / tau_R uses tau_R [fm/c] = 5*(eta/s)*hbar_c / T.
    """
    # Logarithmic time grid in u = ln(tau) for high resolution across 3 decades
    u = np.linspace(math.log(tau0), math.log(tau_max), n_grid)
    tau = np.exp(u)
    du = u[1] - u[0]

    # Initial condition scale Lambda_0 such that T(tau0) = T0
    y0 = 1.0 + xi0
    H0 = float(H_energy(y0))
    lam0_4 = (T0**4) / H0

    # Precompute kernel matrices H((tau_i / tau_j)^2) for j <= i
    ratio_sq = (tau[:, None] / tau[None, :]) ** 2  # (N, N)
    tril_mask = np.tril(np.ones((n_grid, n_grid), dtype=bool))
    H_mat = np.zeros((n_grid, n_grid), dtype=np.float64)
    H_mat[tril_mask] = H_energy(ratio_sq[tril_mask])

    y0_vec = y0 * (tau / tau0) ** 2
    H_init = H_energy(y0_vec)

    # Helper: exact exponential-trapezoidal quadrature of int_{phi_0}^{phi_i} exp(-(phi_i - phi')) g(phi') dphi'
    # Exact for piecewise-linear g(phi') on every interval [phi_j, phi_{j+1}], unconditionally stable for Delta_phi >> 1!
    def _exp_volterra(phi_vec: np.ndarray, g_mat: np.ndarray) -> np.ndarray:
        # g_mat[i, j] = g(tau_i, tau_j) for j <= i
        dphi_step = np.diff(phi_vec)  # (N-1,)
        # Weight functions: w1(d) = 1 - (1 - e^-d)/d, w0(d) = (1 - e^-d)/d - e^-d
        small = dphi_step < 1e-4
        ds = np.where(small, 1.0, dphi_step)
        ex = np.exp(-np.clip(ds, 0.0, 200.0))
        one_m_ex_over_d = (1.0 - ex) / ds
        w1 = np.where(small, 0.5 * dphi_step - (dphi_step**2) / 6.0, 1.0 - one_m_ex_over_d)
        w0 = np.where(small, 0.5 * dphi_step - (dphi_step**2) / 3.0, one_m_ex_over_d - ex)

        out = np.zeros(n_grid, dtype=np.float64)
        for i in range(1, n_grid):
            # Intervals j = 0 .. i-1
            dec = np.exp(-np.clip(phi_vec[i] - phi_vec[1 : i + 1], 0.0, 200.0))
            out[i] = float(np.sum(dec * (w1[:i] * g_mat[i, 1 : i + 1] + w0[:i] * g_mat[i, :i])))
        return out

    # Initial guess: ideal Bjorken T(tau) = T0 * (tau0/tau)^(1/3)
    T = T0 * (tau0 / tau) ** (1.0 / 3.0)
    c_tauR = 5.0 * eta_over_s * HBAR_C  # tau_R = c_tauR / T [fm/c]

    for it in range(max_iter):
        inv_tauR = T / c_tauR  # [fm^-1]
        integrand_phi = tau * inv_tauR  # dimensionless
        phi = np.zeros(n_grid, dtype=np.float64)
        phi[1:] = np.cumsum(0.5 * (integrand_phi[:-1] + integrand_phi[1:]) * du)

        D_init = np.exp(-np.clip(phi, 0.0, 200.0))
        g_energy = H_mat * (T**4)[None, :]
        T4_new = D_init * lam0_4 * H_init + _exp_volterra(phi, g_energy)
        T_new = np.maximum(T4_new, 1e-30) ** 0.25

        rel_err = float(np.max(np.abs(T_new - T) / np.maximum(T, 1e-12)))
        T = 0.85 * T_new + 0.15 * T
        if rel_err < tol:
            T = T_new
            break

    # Final exact moments P_L / eps and P_T / eps using converged T(tau)
    inv_tauR = T / c_tauR
    integrand_phi = tau * inv_tauR
    phi = np.zeros(n_grid, dtype=np.float64)
    phi[1:] = np.cumsum(0.5 * (integrand_phi[:-1] + integrand_phi[1:]) * du)
    D_init = np.exp(-np.clip(phi, 0.0, 200.0))

    HL_mat = np.zeros((n_grid, n_grid), dtype=np.float64)
    HL_mat[tril_mask] = H_longitudinal(ratio_sq[tril_mask])
    HL_init = H_longitudinal(y0_vec)

    eps_proxy = T**4
    PL_proxy = (1.0 / 3.0) * (D_init * lam0_4 * HL_init + _exp_volterra(phi, HL_mat * (T**4)[None, :]))
    PL_over_eps = np.clip(PL_proxy / eps_proxy, 0.0, 1.0)
    PT_over_eps = 0.5 * (1.0 - PL_over_eps)
    PL_over_PT = PL_over_eps / np.maximum(PT_over_eps, 1e-12)

    w = tau * inv_tauR
    w_tilde = (tau * T / HBAR_C) / (4.0 * math.pi * eta_over_s)

    return BjorkenTrajectory(
        tau=tau,
        T=T,
        PL_over_eps=PL_over_eps,
        PT_over_eps=PT_over_eps,
        PL_over_PT=PL_over_PT,
        w=w,
        w_tilde=w_tilde,
        eta_over_s=eta_over_s,
        xi0=xi0,
        label=label or f"Exact RTA (xi0={xi0:g})",
    )


def solve_dnmr_hydro(
    tau0: float = 0.1,
    tau_max: float = 40.0,
    T0: float = 0.60,
    xi0: float = 10.0,
    eta_over_s: float = 1.0 / (4.0 * math.pi),
    n_grid: int = 260,
    label: str = "",
) -> BjorkenTrajectory:
    """Solve 2nd-order conformal DNMR hydrodynamics in 0+1D Bjorken flow.
    Conformal RTA transport coefficients:
      tau_pi = 5*(eta/s)/T,  beta_pi = 4*eps/15,  lambda_pi = 38/21.
    State variables: (ln(T), pi_bar = pi / eps).
    """
    u_eval = np.linspace(math.log(tau0), math.log(tau_max), n_grid)
    c_tauR = 5.0 * eta_over_s * HBAR_C

    # Initial pi_bar = 1/3 - P_L/eps matching RS initial state xi0
    y0 = 1.0 + xi0
    pl0 = float((1.0 / 3.0) * H_longitudinal(y0) / H_energy(y0))
    pi_bar0 = (1.0 / 3.0) - pl0

    def rhs(u: float, y: np.ndarray) -> np.ndarray:
        lnT, pbar = y
        tau = math.exp(u)
        T = math.exp(lnT)
        w = tau * T / c_tauR
        # d(ln eps)/du = -4/3 + pbar => d(ln T)/du = -1/3 + pbar/4
        dlnT_du = -1.0 / 3.0 + 0.25 * pbar
        # d(pbar)/du = -w*pbar + 16/45 - (38/21)*pbar - pbar*(-4/3 + pbar)
        #            = -w*pbar + 16/45 - (10/21)*pbar - pbar^2
        dpbar_du = -w * pbar + (16.0 / 45.0) - (10.0 / 21.0) * pbar - pbar * pbar
        return np.array([dlnT_du, dpbar_du], dtype=np.float64)

    sol = solve_ivp(rhs, (u_eval[0], u_eval[-1]), [math.log(T0), pi_bar0], t_eval=u_eval, rtol=1e-10, atol=1e-12, method="Radau")
    tau = np.exp(u_eval)
    T = np.exp(sol.y[0])
    pbar = sol.y[1]
    PL_over_eps = (1.0 / 3.0) - pbar
    PT_over_eps = (1.0 / 3.0) + 0.5 * pbar
    PL_over_PT = PL_over_eps / np.maximum(PT_over_eps, 1e-12)
    w = tau * T / c_tauR
    w_tilde = (tau * T / HBAR_C) / (4.0 * math.pi * eta_over_s)

    return BjorkenTrajectory(
        tau=tau,
        T=T,
        PL_over_eps=PL_over_eps,
        PT_over_eps=PT_over_eps,
        PL_over_PT=PL_over_PT,
        w=w,
        w_tilde=w_tilde,
        eta_over_s=eta_over_s,
        xi0=xi0,
        label=label or f"DNMR (xi0={xi0:g})",
    )


def solve_ahydro(
    tau0: float = 0.1,
    tau_max: float = 40.0,
    T0: float = 0.60,
    xi0: float = 10.0,
    eta_over_s: float = 1.0 / (4.0 * math.pi),
    n_grid: int = 260,
    label: str = "",
) -> BjorkenTrajectory:
    """Solve 0+1D conformal Anisotropic Hydrodynamics (aHydro, Tinti-Florkowski / Strickland 2018).
    Uses exact moments I_200 (energy) and I_202 (longitudinal pressure) with RS ansatz (Lambda, y = 1 + xi).
    """
    u_eval = np.linspace(math.log(tau0), math.log(tau_max), n_grid)
    c_tauR = 5.0 * eta_over_s * HBAR_C
    y0 = 1.0 + xi0
    lam0 = T0 / (float(H_energy(y0)) ** 0.25)

    def _dH_dy(y: float) -> float:
        eps = 1e-5 * max(y, 1.0)
        return float(H_energy(y + eps) - H_energy(y - eps)) / (2.0 * eps)

    def _dHL_dy(y: float) -> float:
        eps = 1e-5 * max(y, 1.0)
        return float(H_longitudinal(y + eps) - H_longitudinal(y - eps)) / (2.0 * eps)

    def rhs(u: float, state: np.ndarray) -> np.ndarray:
        lnLam, lny = state
        tau = math.exp(u)
        lam = math.exp(lnLam)
        y = math.exp(lny)

        H = float(H_energy(y))
        HL = float(H_longitudinal(y))
        T = lam * (H ** 0.25)
        w = tau * T / c_tauR

        # Exact energy conservation: d ln(lam^4 H) / du = -(1 + PL/eps) = -(1 + HL/(3H))
        # Exact 2nd-moment (P_L) relaxation in conformal RTA:
        # d(P_L)/du + 3*P_L - I_{204}? Better: standard Tinti-Florkowski P_L moment equation:
        # Wait: in conformal RS ansatz, exact moment equation for M^{zz} = P_L is:
        # d(ln(lam^4 HL))/du = -(3 - 2*I4/HL?) -> Exact Bjorken streaming of f(p_T, sqrt(y) p_z):
        # Under free streaming, y(tau) = y0 * (tau/tau0)^2 => d(ln y)/du = 2, d(ln lam)/du = 0!
        # Under pure relaxation, d(T)/du = 0 and d(P_L)/du = -w * (P_L - eps/3)!
        # Combining both (exact operator splitting = exact 0+1D aHydro!):
        #   4 dlnLam/du + (y H'/H) dlny/du = -(1 + HL/(3H))              [energy conservation]
        #   4 dlnLam/du + (y HL'/HL) dlny/du = -3 + 2*(1 + y HL'/HL? no: check free streaming!)
        # Let's check free streaming: dlnLam/du = 0, dlny/du = 2 =>
        #   LHS_1 = 2 y H'/H. Is 2 y H'/H == -(1 + HL/(3H))?
        #   Check analytically! H(y) = (1/2) int du / (1 + (y-1)u^2)^2
        #   H'(y) = - int du u^2 / (1 + (y-1)u^2)^3.
        #   Integrate by parts on H(y): exact identity 2 y H'(y) = -(H(y) + HL(y)/3)!
        #   YES! And for HL(y), free streaming gives LHS_2 = 2 y HL'/HL!
        #   Adding exact RTA relaxation to the P_L equation:
        #   d(ln PL)/du = 2 y HL'/HL + w * (H/HL - 1)   (since P_L/P_eq = HL/H, so (P_eq - P_L)/P_L = H/HL - 1)!
        # Wait: check that!
        #   Eq 1: 4 dlnLam/du + (y H'/H) dlny/du = 2 (y H'/H)
        #   Eq 2: 4 dlnLam/du + (y HL'/HL) dlny/du = 2 (y HL'/HL) + w * (H/HL - 1)
        # Subtract Eq 1 from Eq 2:
        #   (y HL'/HL - y H'/H) * (dlny/du - 2) = w * (H/HL - 1)
        # THAT IS EXACT, CLOSED-FORM, AND SATISFIES BOTH FREE STREAMING AND EQUILIBRIUM IDENTICALLY!
        a1 = y * _dH_dy(y) / H
        a2 = y * _dHL_dy(y) / HL
        denom = a2 - a1
        if abs(denom) < 1e-12:
            dlny_du = 2.0
        else:
            dlny_du = 2.0 + w * (H / HL - 1.0) / denom
        dlnLam_du = 0.25 * a1 * (2.0 - dlny_du)
        return np.array([dlnLam_du, dlny_du], dtype=np.float64)

    sol = solve_ivp(rhs, (u_eval[0], u_eval[-1]), [math.log(lam0), math.log(y0)], t_eval=u_eval, rtol=1e-9, atol=1e-11, method="Radau")
    tau = np.exp(u_eval)
    lam = np.exp(sol.y[0])
    y = np.exp(sol.y[1])
    H = H_energy(y)
    HL = H_longitudinal(y)
    T = lam * (H ** 0.25)
    PL_over_eps = HL / (3.0 * H)
    PT_over_eps = 0.5 * (1.0 - PL_over_eps)
    PL_over_PT = PL_over_eps / np.maximum(PT_over_eps, 1e-12)
    w = tau * T / c_tauR
    w_tilde = (tau * T / HBAR_C) / (4.0 * math.pi * eta_over_s)

    return BjorkenTrajectory(
        tau=tau,
        T=T,
        PL_over_eps=PL_over_eps,
        PT_over_eps=PT_over_eps,
        PL_over_PT=PL_over_PT,
        w=w,
        w_tilde=w_tilde,
        eta_over_s=eta_over_s,
        xi0=xi0,
        label=label or f"aHydro (xi0={xi0:g})",
    )


def navier_stokes_PL_over_PT(w: np.ndarray) -> np.ndarray:
    """First-order conformal Navier-Stokes P_L/P_T(w) where w = tau / tau_R = tau*T / (5 eta/s)."""
    pi_bar = 16.0 / (45.0 * np.maximum(w, 1e-6))
    pl = (1.0 / 3.0) - pi_bar
    pt = (1.0 / 3.0) + 0.5 * pi_bar
    return pl / pt

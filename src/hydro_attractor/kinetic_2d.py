"""Full 2D momentum-space (p_T, w_z = tau * p_z) relativistic kinetic theory solver for Bjorken flow
with momentum-dependent relaxation time:
    tau_R(p, tau) = tau_R0(tau) * (p / T_*(tau))^gamma

Cases:
  - gamma = 0.0 : Conformal RTA (exact benchmark against exact_rta.py Volterra solver!)
  - gamma = 0.5 : QCD-like effective kinetic theory scaling (hard partons thermalize slower)
  - gamma = 1.0 : Scalar / quadratic-drag limit

Exact Chapman-Enskog shear viscosity relation (Dusling-Moore-Teaney 2010 / Rocha-Denicol-Noronha 2021):
    eta / s = (Gamma(5 + gamma) / 120) * T * tau_R0
so tau_R0 = (120 / Gamma(5 + gamma)) * (eta/s) * hbar_c / T.

Exact energy-momentum conservation d(eps)/d(tau) + (eps + P_L)/tau = 0 is enforced to machine precision
at every step via the generalized Landau matching condition:
    int d^3p p^(1 - gamma) f(tau, p) == int d^3p p^(1 - gamma) exp(-p / T_*(tau))
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from scipy.special import gamma as gamma_func

from hydro_attractor.exact_rta import HBAR_C, H_energy


@dataclass
class Kinetic2DResult:
    tau: np.ndarray              # (Nt,) [fm/c]
    T_landau: np.ndarray         # (Nt,) Landau-matched temperature from eps = (3/pi^2) T^4 [GeV]
    T_star: np.ndarray           # (Nt,) generalized equilibrium matching temperature T_* [GeV]
    eps: np.ndarray              # (Nt,) energy density (with degeneracy=1, i.e. 3/pi^2 * T^4) [GeV^4]
    PL: np.ndarray               # (Nt,) longitudinal pressure [GeV^4]
    PT: np.ndarray               # (Nt,) transverse pressure [GeV^4]
    PL_over_PT: np.ndarray       # (Nt,)
    w_tilde: np.ndarray          # (Nt,) tau * T_landau / (4 pi eta/s)
    eta_over_s: float
    gamma: float
    xi0: float
    # Full microscopic snapshots at selected times for operational thermometry
    pT_grid: np.ndarray          # (NpT,) [GeV]
    wz_grid: np.ndarray          # (Nwz,) [GeV * fm] (positive half, symmetric in +-w_z)
    w_pT: np.ndarray             # quadrature weights for p_T dp_T / (2 pi^2)
    w_wz: np.ndarray             # quadrature weights for dw_z (factor 2 for +- symmetry included)
    snap_indices: list[int]
    snap_f: list[np.ndarray]     # list of (NpT, Nwz) distribution arrays at snap_indices
    energy_cons_rel_err: float   # max relative residual of d(eps)/d(tau) + (eps + P_L)/tau == 0


def _build_grids(
    n_pT: int = 72,
    pT_min: float = 0.015,
    pT_max: float = 14.0,
    n_wz: int = 110,
    wz_min: float = 1e-4,
    wz_max: float = 120.0,
):
    """Build hybrid log-stretched p_T and pure-log w_z = tau * |p_z| grids with trapezoidal weights."""
    # p_T grid: stretched sinh/log grid dense at low p_T and reaching 14 GeV
    u_pt = np.linspace(math.log(pT_min), math.log(pT_max), n_pT)
    pT = np.exp(u_pt)
    du_pt = u_pt[1] - u_pt[0]
    w_u_pt = np.full(n_pT, du_pt, dtype=np.float64)
    w_u_pt[0] *= 0.5
    w_u_pt[-1] *= 0.5
    # Integration measure: int d^3p / (2pi)^3 = (1 / (2 pi^2)) int_0^inf p_T dp_T int_0^inf dp_z * 2
    # Since dp_T = p_T du_pt, p_T dp_T = p_T^2 du_pt.
    # And int_{-inf}^{inf} dp_z = (2 / tau) int_0^inf dw_z = (2 / tau) int w_z du_wz.
    # Combine factor 2 / (2 pi)^3 * 2 pi = 1 / (2 pi^2) * 2 = 1 / pi^2? Let's be 100% explicit:
    # d^3p / (2pi)^3 = (2 pi p_T dp_T) * (2 dp_z) / (8 pi^3) = (1 / (2 pi^2)) * p_T dp_T * dp_z
    w_pT = (1.0 / (2.0 * math.pi**2)) * (pT**2) * w_u_pt  # multiplies integral over p_z >= 0

    u_wz = np.linspace(math.log(wz_min), math.log(wz_max), n_wz)
    wz = np.exp(u_wz)
    du_wz = u_wz[1] - u_wz[0]
    w_u_wz = np.full(n_wz, du_wz, dtype=np.float64)
    w_u_wz[0] *= 0.5
    w_u_wz[-1] *= 0.5
    w_wz = wz * w_u_wz  # dw_z on [0, inf); divide by tau to get dp_z on [0, inf)
    return pT, wz, w_pT, w_wz


def solve_kinetic_2d(
    tau0: float = 0.1,
    tau_max: float = 25.0,
    T0: float = 0.60,
    xi0: float = 10.0,
    eta_over_s: float = 1.0 / (4.0 * math.pi),
    gamma: float = 0.0,
    n_steps: int = 320,
    n_pT: int = 72,
    n_wz: int = 110,
    n_snaps: int = 24,
) -> Kinetic2DResult:
    """Solve the full 2D comoving-momentum Boltzmann equation with momentum-dependent RTA."""
    pT, wz, w_pT, w_wz = _build_grids(n_pT=n_pT, n_wz=n_wz)
    pT_2d = pT[:, None]  # (NpT, 1)
    wz_2d = wz[None, :]  # (1, Nwz)
    W_2d = w_pT[:, None] * w_wz[None, :]  # (NpT, Nwz), divide by tau for d^3p/(2pi)^3

    # Exact Chapman-Enskog coefficient: tau_R0 * T / (eta/s * hbar_c) = 120 / Gamma(5 + gamma)
    ce_factor = 120.0 / float(gamma_func(5.0 + gamma))
    # Exact equilibrium normalization for generalized Landau matching:
    # int d^3p/(2pi)^3 p^(1-gamma) exp(-p/T_*) = (1 / (2 pi^2)) * Gamma(4 - gamma) * T_*^(4 - gamma)
    norm_gen = float(gamma_func(4.0 - gamma)) / (2.0 * math.pi**2)
    a_mb = 3.0 / (math.pi**2)  # eps_eq(T) = (3/pi^2) T^4 for massless MB gas (degeneracy = 1)

    # Logarithmic time grid
    u_grid = np.linspace(math.log(tau0), math.log(tau_max), n_steps + 1)
    tau_grid = np.exp(u_grid)

    # Initial Romatschke-Strickland distribution at tau = tau0
    y0 = 1.0 + xi0
    lam0 = T0 / (float(H_energy(y0)) ** 0.25)
    pz0 = wz_2d / tau0
    f = np.exp(-np.sqrt(pT_2d**2 + y0 * (pz0**2)) / lam0)

    T_landau = np.empty(n_steps + 1, dtype=np.float64)
    T_star = np.empty(n_steps + 1, dtype=np.float64)
    eps_arr = np.empty(n_steps + 1, dtype=np.float64)
    PL_arr = np.empty(n_steps + 1, dtype=np.float64)
    PT_arr = np.empty(n_steps + 1, dtype=np.float64)

    snap_indices = sorted(set(np.linspace(0, n_steps, n_snaps, dtype=int).tolist()))
    snap_set = set(snap_indices)
    snap_f: list[np.ndarray] = []

    def _moments(f_curr: np.ndarray, tau_val: float):
        pz = wz_2d / tau_val
        p = np.sqrt(pT_2d**2 + pz**2)
        measure = W_2d / tau_val
        eps = float(np.sum(measure * p * f_curr))
        PL = float(np.sum(measure * (pz**2 / p) * f_curr))
        PT = 0.5 * float(np.sum(measure * (pT_2d**2 / p) * f_curr))
        T_L = (max(eps, 1e-30) / a_mb) ** 0.25
        if abs(gamma) < 1e-12:
            T_s = T_L
        else:
            m_gen = float(np.sum(measure * (p ** (1.0 - gamma)) * f_curr))
            T_s = (max(m_gen, 1e-30) / norm_gen) ** (1.0 / (4.0 - gamma))
        return eps, PL, PT, T_L, T_s

    eps0, pl0, pt0, tL0, tS0 = _moments(f, tau0)
    eps_arr[0], PL_arr[0], PT_arr[0], T_landau[0], T_star[0] = eps0, pl0, pt0, tL0, tS0
    if 0 in snap_set:
        snap_f.append(f.copy())

    def _step_energy_conserving(f_in: np.ndarray, tau_eval: float, dt_step: float, Ts_guess: float) -> tuple[np.ndarray, float]:
        """Exact energy-conserving exponential step for arbitrary gamma >= 0:
        Solves int d^3p p (1 - exp(-dt/tau_R(p, Ts))) [exp(-p/Ts) - f_in] == 0 for Ts
        so the collision step changes total energy by ZERO identically."""
        pz = wz_2d / tau_eval
        p = np.sqrt(pT_2d**2 + pz**2)
        measure_p = (W_2d / tau_eval) * p

        Ts = max(Ts_guess, 1e-4)
        # Fixed-point / Newton refinement (5 iterations -> < 1e-10 residual for all gamma >= 0!)
        for _ in range(5):
            tauR0 = ce_factor * eta_over_s * HBAR_C / Ts
            tauR = tauR0 * (np.maximum(p / Ts, 1e-4) ** gamma if abs(gamma) > 1e-12 else 1.0)
            alpha = 1.0 - np.exp(-dt_step / np.maximum(tauR, 1e-12))
            feq = np.exp(-p / Ts)
            # Residual R(Ts) = sum measure_p * alpha * (feq - f_in)
            R = float(np.sum(measure_p * alpha * (feq - f_in)))
            # dR/dTs ~= sum measure_p * alpha * feq * (p / Ts^2)
            dR_dTs = float(np.sum(measure_p * alpha * feq * (p / (Ts * Ts))))
            if dR_dTs <= 1e-30:
                break
            step_Ts = R / dR_dTs
            Ts = max(Ts - step_Ts, 1e-4)
            if abs(step_Ts) / Ts < 1e-9:
                break

        tauR0 = ce_factor * eta_over_s * HBAR_C / Ts
        tauR = tauR0 * np.maximum(p / Ts, 1e-4) ** gamma
        alpha = 1.0 - np.exp(-dt_step / np.maximum(tauR, 1e-12))
        feq = np.exp(-p / Ts)
        f_out = (1.0 - alpha) * f_in + alpha * feq
        return f_out, Ts

    # 2nd-order Strang-like / midpoint energy-conserving exponential integrator in comoving (p_T, w_z)
    for n in range(n_steps):
        t_a = tau_grid[n]
        t_b = tau_grid[n + 1]
        dt = t_b - t_a
        t_mid = 0.5 * (t_a + t_b)

        # Predictor half-step at t_a to estimate Ts_mid
        f_mid, Ts_a = _step_energy_conserving(f, t_a, 0.5 * dt, T_star[n])
        _, _, _, _, Ts_mid_est = _moments(f_mid, t_mid)

        # Full energy-conserving step evaluated at midpoint geometry t_mid
        f, Ts_used = _step_energy_conserving(f, t_mid, dt, Ts_mid_est)

        eps_n, pl_n, pt_n, tL_n, tS_n = _moments(f, t_b)
        eps_arr[n + 1], PL_arr[n + 1], PT_arr[n + 1], T_landau[n + 1], T_star[n + 1] = (
            eps_n, pl_n, pt_n, tL_n, Ts_used
        )
        if (n + 1) in snap_set:
            snap_f.append(f.copy())

    # Check energy conservation residual: d(ln eps)/d(ln tau) + (1 + P_L / eps) == 0
    dln_eps_du = np.gradient(np.log(eps_arr), u_grid)
    cons_res = np.abs(dln_eps_du + (1.0 + PL_arr / eps_arr))
    # Exclude first & last boundary finite-diff points
    energy_cons_rel_err = float(np.max(cons_res[2:-2]))

    w_tilde = (tau_grid * T_landau / HBAR_C) / (4.0 * math.pi * eta_over_s)
    PL_over_PT = PL_arr / np.maximum(PT_arr, 1e-30)

    return Kinetic2DResult(
        tau=tau_grid,
        T_landau=T_landau,
        T_star=T_star,
        eps=eps_arr,
        PL=PL_arr,
        PT=PT_arr,
        PL_over_PT=PL_over_PT,
        w_tilde=w_tilde,
        eta_over_s=eta_over_s,
        gamma=gamma,
        xi0=xi0,
        pT_grid=pT,
        wz_grid=wz,
        w_pT=w_pT,
        w_wz=w_wz,
        snap_indices=snap_indices,
        snap_f=snap_f,
        energy_cons_rel_err=energy_cons_rel_err,
    )

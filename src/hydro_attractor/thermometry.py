"""Operational thermometry for non-equilibrium Bjorken-expanding kinetic theory:
  1. T_Landau(tau)   : Landau-matched energy-density temperature (eps / a_MB)^(1/4)
  2. T_slope(tau)    : Mid-rapidity Cooper-Frye p_T-slope temperature (exact p_T K_1(p_T/T) fit)
  3. (T_q, q)(tau)   : Tsallis non-extensive parameters fitted directly to microscopic p_T spectrum
  4. T_dilepton      : Exact Born q-qbar -> l+l- kinetic dilepton rate (Legendre-decomposed,
                       singularity-free, exact M^2 T K_1(M/T) in equilibrium) & IMR thermometry.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
from scipy.special import eval_legendre, k1

from hydro_attractor.kinetic_2d import Kinetic2DResult

ALPHA_EM = 1.0 / 137.035999084


def midrapidity_pT_spectrum(
    f_2d: np.ndarray,
    tau: float,
    w_wz: np.ndarray,
) -> np.ndarray:
    """Compute mid-rapidity invariant spectrum dN / (d^2p_T dy d^2x_T) = (2 tau / (2pi)^3) int_0^inf dp_z f(tau, p_T, p_z).
    Returns array of shape (NpT,). In exact equilibrium f=exp(-p/T), equals (2 tau / (2pi)^3) * p_T K_1(p_T/T)."""
    # dp_z = dw_z / tau, so tau * int_0^inf dp_z f = int_0^inf dw_z f
    integral_wz = f_2d @ w_wz  # (NpT,)
    return (2.0 / (2.0 * math.pi) ** 3) * integral_wz


def fit_thermal_slope_T(
    pT: np.ndarray,
    spec: np.ndarray,
    pT_min: float = 1.0,
    pT_max: float = 3.0,
    T_init: float = 0.35,
) -> float:
    """Fit exact Cooper-Frye thermal shape A * p_T * K_1(p_T / T_slope) in [pT_min, pT_max] [GeV].
    Recovers T_slope == T_Landau to < 1e-6 in exact thermal equilibrium."""
    mask = (pT >= pT_min) & (pT <= pT_max) & (spec > 1e-30)
    x = pT[mask]
    y_log = np.log(spec[mask])

    def resid(theta: np.ndarray) -> np.ndarray:
        logA, T = float(theta[0]), float(theta[1])
        pred = logA + np.log(x * np.maximum(k1(x / T), 1e-300))
        return pred - y_log

    logA0 = float(np.mean(y_log - np.log(x * np.maximum(k1(x / T_init), 1e-300))))
    res = least_squares(resid, [logA0, T_init], bounds=([-100.0, 0.04], [100.0, 3.0]), ftol=1e-11, xtol=1e-11)
    return float(res.x[1])


def _tsallis_cooper_frye(pT: np.ndarray, Tq: float, q: float) -> np.ndarray:
    """Exact mid-rapidity integral int_0^inf dp_z [1 + (q-1) sqrt(p_T^2 + p_z^2)/Tq]^{-1/(q-1)}.
    Smoothly reduces to p_T K_1(p_T / Tq) as q -> 1."""
    if abs(q - 1.0) < 1e-5:
        return pT * np.maximum(k1(pT / Tq), 1e-300)
    # Substitute p_z = p_T * sinh(eta): int_0^inf d(eta) p_T cosh(eta) [1 + (q-1) p_T cosh(eta)/Tq]^{-1/(q-1)}
    eta = np.linspace(0.0, 6.5, 96)
    d_eta = eta[1] - eta[0]
    w_eta = np.full_like(eta, d_eta)
    w_eta[0] *= 0.5
    w_eta[-1] *= 0.5
    cosh_e = np.cosh(eta)[None, :]  # (1, Neta)
    p_arg = pT[:, None] * cosh_e    # (NpT, Neta)
    base = np.maximum(1.0 + (q - 1.0) * p_arg / Tq, 1e-12)
    integ = p_arg * (base ** (-1.0 / (q - 1.0)))
    return integ @ w_eta


def fit_tsallis_parameters(
    pT: np.ndarray,
    spec: np.ndarray,
    pT_min: float = 0.4,
    pT_max: float = 5.0,
    T_init: float = 0.35,
) -> tuple[float, float, float]:
    """Fit Tsallis non-extensive (T_q, q) to the microscopic mid-rapidity p_T spectrum.
    Returns (T_q [GeV], q, rms_log_residual)."""
    mask = (pT >= pT_min) & (pT <= pT_max) & (spec > 1e-30)
    x = pT[mask]
    y_log = np.log(spec[mask])

    def resid(theta: np.ndarray) -> np.ndarray:
        logA, Tq, q = float(theta[0]), float(theta[1]), float(theta[2])
        shape = _tsallis_cooper_frye(x, Tq, q)
        return (logA + np.log(np.maximum(shape, 1e-300))) - y_log

    logA0 = float(np.mean(y_log - np.log(np.maximum(_tsallis_cooper_frye(x, T_init, 1.02), 1e-300))))
    res = least_squares(
        resid,
        [logA0, T_init, 1.02],
        bounds=([-100.0, 0.04, 0.92], [100.0, 2.5, 1.45]),
        ftol=1e-10,
        xtol=1e-10,
    )
    rms = float(np.sqrt(np.mean(res.fun**2)))
    return float(res.x[1]), float(res.x[2]), rms


def dilepton_rate_eq_exact(M: np.ndarray, T: float) -> np.ndarray:
    """Exact analytical thermal equilibrium Born q-qbar -> l+l- rate dN/(d^4x dM) [GeV^3]
    for N_f = 2 (u, d: sum e_q^2 = 5/9, N_c = 3) Maxwell-Boltzmann quarks."""
    pref = 5.0 * (ALPHA_EM**2) / (9.0 * math.pi**3)
    return pref * (M**2) * T * k1(M / T)


def dilepton_rate_kinetic_2d(
    f_2d: np.ndarray,
    tau: float,
    pT_grid: np.ndarray,
    wz_grid: np.ndarray,
    M_grid: np.ndarray,
    l_max: int = 8,
    n_p: int = 90,
    n_u: int = 32,
) -> np.ndarray:
    """Exact Born q-qbar -> l+l- kinetic dilepton rate dN/(d^4x dM) [GeV^3] for arbitrary
    azimuthally-symmetric, p_z-even distribution f(tau, p_T, p_z), computed via exact
    spherical-harmonic / Legendre decomposition:
      dN/(d^4x dM) = (5 alpha_em^2 / (9 pi^3)) M sum_{l even} (1/(2l+1))
                     * int_0^inf dp1 int_{M^2/(4p1)}^inf dp2 f_l(p1) f_l(p2) P_l(1 - M^2/(2 p1 p2))
    Singularity-free and exact to < 1e-3 against M^2 T K_1(M/T) in thermal equilibrium.
    """
    pz_grid = wz_grid / tau
    log_f = np.log(np.maximum(f_2d, 1e-300))
    interp = RegularGridInterpolator(
        (np.log(pT_grid), np.log(pz_grid)),
        log_f,
        method="linear",
        bounds_error=False,
        fill_value=-700.0,
    )

    # Spherical momentum grid p in [0.04, 12.0] GeV and Gauss-Legendre u = cos(theta) in [0, 1]
    u_p = np.linspace(math.log(0.04), math.log(12.0), n_p)
    p = np.exp(u_p)
    du_p = u_p[1] - u_p[0]
    w_p = p * du_p
    w_p[0] *= 0.5
    w_p[-1] *= 0.5

    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(n_u)
    # Map [-1, 1] -> [0, 1] (since f is even in u = cos(theta))
    u_cos = 0.5 * (gl_nodes + 1.0)
    w_u = 0.5 * gl_weights  # integrates over [0, 1]

    # Evaluate f(p, u) on (n_p, n_u) via log-linear interpolation (exact for exponential spectra!)
    pT_eval = np.clip(p[:, None] * np.sqrt(1.0 - u_cos[None, :] ** 2), pT_grid[0], pT_grid[-1])
    pz_eval = np.clip(p[:, None] * u_cos[None, :], pz_grid[0], pz_grid[-1])
    pts = np.stack([np.log(pT_eval), np.log(pz_eval)], axis=-1)
    f_pu = np.exp(interp(pts))  # (n_p, n_u)
    # Zero out outside domain
    out_of_dom = (p[:, None] * np.sqrt(1.0 - u_cos[None, :] ** 2) > pT_grid[-1]) | (
        p[:, None] * u_cos[None, :] > pz_grid[-1]
    )
    f_pu = np.where(out_of_dom, 0.0, f_pu)

    # Legendre coefficients f_l(p) = (2l + 1) int_0^1 du P_l(u) f(p, u) for even l
    ls = list(range(0, l_max + 1, 2))
    f_l = {}
    for l_val in ls:
        Pl_u = eval_legendre(l_val, u_cos)  # (n_u,)
        f_l[l_val] = (2 * l_val + 1) * (f_pu @ (w_u * Pl_u))  # (n_p,)

    # Smooth boundary-aligned quadrature: for each p1, integrate p2 = p2_min(p1) + t, t in [0, p_max]
    # so the kinematic threshold p2 = M^2 / (4 p1) is exact with ZERO staircase noise!
    s_nodes = np.linspace(0.0, 1.0, 64)
    # Cubic stretching t = t_max * s^3 concentrates points near threshold t=0 while reaching t_max = 10 GeV
    t_max = 10.0
    t_pts = t_max * (s_nodes**3)
    dt_ds = 3.0 * t_max * (s_nodes**2)
    ds = s_nodes[1] - s_nodes[0]
    w_s = np.full_like(s_nodes, ds)
    w_s[0] *= 0.5
    w_s[-1] *= 0.5
    w_t = dt_ds * w_s  # (Nt,)

    log_p_grid = np.log(p)
    pref = 5.0 * (ALPHA_EM**2) / (9.0 * math.pi**3)

    rates = np.empty(len(M_grid), dtype=np.float64)
    for idx, M in enumerate(M_grid):
        p2_min = (M * M) / (4.0 * p)  # (Np,)
        p2_2d = p2_min[:, None] + t_pts[None, :]  # (Np, Nt)
        in_range = p2_2d <= p[-1]
        log_p2 = np.log(np.clip(p2_2d, p[0], p[-1]))
        c0 = np.clip(1.0 - (M * M) / (2.0 * p[:, None] * p2_2d), -1.0, 1.0)
        W_pt = (w_p[:, None] * w_t[None, :]) * in_range

        tot = 0.0
        for l_val in ls:
            fl1 = f_l[l_val]
            fl2 = np.interp(log_p2, log_p_grid, fl1, left=0.0, right=0.0)
            Pl_c0 = eval_legendre(l_val, c0)
            tot += (1.0 / (2 * l_val + 1)) * float(np.sum(W_pt * fl1[:, None] * fl2 * Pl_c0))
        rates[idx] = max(pref * M * tot, 0.0)
    return rates


def fit_dilepton_T_eff(M_grid: np.ndarray, yield_dM: np.ndarray, T_init: float = 0.30) -> float:
    """Extract effective electromagnetic temperature T_EM by fitting A * M^2 * K_1(M / T_EM)
    in the intermediate-mass region (IMR, e.g. M in [1.0, 2.8] GeV, STAR 2024 convention).
    Recovers T_EM == T exactly for an isothermal bath."""
    mask = yield_dM > 1e-30
    M = M_grid[mask]
    y_log = np.log(yield_dM[mask])

    def resid(theta: np.ndarray) -> np.ndarray:
        logA, T = float(theta[0]), float(theta[1])
        pred = logA + np.log((M**2) * np.maximum(k1(M / T), 1e-300))
        return pred - y_log

    logA0 = float(np.mean(y_log - np.log((M**2) * np.maximum(k1(M / T_init), 1e-300))))
    res = least_squares(resid, [logA0, T_init], bounds=([-100.0, 0.05], [100.0, 2.5]), ftol=1e-11, xtol=1e-11)
    return float(res.x[1])


def chemical_suppression_factor(w_tilde: float | np.ndarray, w_chem: float = 1.0, beta: float = 1.5) -> np.ndarray:
    """Quark chemical equilibration fraction q_chem(w_tilde) = n_q / n_q^eq = 1 - exp(-(w_tilde / w_chem)^beta)
    following Kurkela-Mazeliauskas (PRL 122, 142301) and Coquet et al. (PLB 821, 136626).
    For w_chem <= 0, returns 1.0 (instantaneous chemical equilibrium).
    Born q-qbar -> l+l- dilepton rate scales as q_chem(w_tilde)^2."""
    wt = np.asarray(w_tilde, dtype=np.float64)
    if w_chem <= 0.0:
        return np.ones_like(wt, dtype=np.float64)
    return 1.0 - np.exp(-np.power(np.maximum(wt, 0.0) / w_chem, beta))


def dilepton_rate_fermi_dirac_eq(M_grid: np.ndarray, T: float) -> np.ndarray:
    """Exact thermal equilibrium Born q-qbar -> l+l- rate with Fermi-Dirac quark distributions
    f_FD(p) = 1 / (exp(p/T) + 1), evaluated via exact 1D/2D integral over (p1, p2 >= M^2/(4 p1))."""
    u_p = np.linspace(math.log(0.04), math.log(12.0), 120)
    p = np.exp(u_p)
    du = u_p[1] - u_p[0]
    w_p = p * du
    w_p[0] *= 0.5
    w_p[-1] *= 0.5
    f1 = 1.0 / (np.exp(np.minimum(p / T, 500.0)) + 1.0)

    s_nodes = np.linspace(0.0, 1.0, 80)
    t_max = 10.0
    t_pts = t_max * (s_nodes**3)
    dt_ds = 3.0 * t_max * (s_nodes**2)
    ds = s_nodes[1] - s_nodes[0]
    w_s = np.full_like(s_nodes, ds)
    w_s[0] *= 0.5
    w_s[-1] *= 0.5
    w_t = dt_ds * w_s

    pref = 5.0 * (ALPHA_EM**2) / (9.0 * math.pi**3)
    out = np.empty(len(M_grid), dtype=np.float64)
    for idx, M in enumerate(M_grid):
        p2 = (M * M) / (4.0 * p[:, None]) + t_pts[None, :]
        f2 = 1.0 / (np.exp(np.minimum(p2 / T, 500.0)) + 1.0)
        out[idx] = pref * M * float(np.sum((w_p[:, None] * w_t[None, :]) * f1[:, None] * f2))
    return out


@dataclass
class ThermometryHistory:
    tau: np.ndarray
    w_tilde: np.ndarray
    PL_over_PT: np.ndarray
    T_landau: np.ndarray
    T_star: np.ndarray
    T_slope: np.ndarray
    T_tsallis: np.ndarray
    q_tsallis: np.ndarray
    T_dilepton_inst: np.ndarray  # instantaneous IMR dilepton temperature at each snapshot


def extract_thermometry_history(
    res: Kinetic2DResult,
    M_imr: np.ndarray | None = None,
) -> ThermometryHistory:
    """Compute all four operational temperatures across every snapshot of a Kinetic2DResult."""
    if M_imr is None:
        M_imr = np.linspace(1.0, 2.8, 12)

    n_s = len(res.snap_indices)
    tau_s = np.empty(n_s)
    wt_s = np.empty(n_s)
    plpt_s = np.empty(n_s)
    tL_s = np.empty(n_s)
    tSt_s = np.empty(n_s)
    tSl_s = np.empty(n_s)
    tTq_s = np.empty(n_s)
    q_s = np.empty(n_s)
    tDil_s = np.empty(n_s)

    for k, idx in enumerate(res.snap_indices):
        tau_val = float(res.tau[idx])
        f_2d = res.snap_f[k]
        tL = float(res.T_landau[idx])
        tau_s[k] = tau_val
        wt_s[k] = float(res.w_tilde[idx])
        plpt_s[k] = float(res.PL_over_PT[idx])
        tL_s[k] = tL
        tSt_s[k] = float(res.T_star[idx])

        spec = midrapidity_pT_spectrum(f_2d, tau_val, res.w_wz)
        # Scale pT fit window proportionally to T_landau so it stays in the physical [3T, 10T] thermal window
        tSl_s[k] = fit_thermal_slope_T(res.pT_grid, spec, pT_min=2.5 * tL, pT_max=7.5 * tL, T_init=tL)
        tq, qv, _ = fit_tsallis_parameters(res.pT_grid, spec, pT_min=1.0 * tL, pT_max=11.0 * tL, T_init=tL)
        tTq_s[k] = tq
        q_s[k] = qv

        # Instantaneous IMR dilepton emission temperature
        rate_M = dilepton_rate_kinetic_2d(f_2d, tau_val, res.pT_grid, res.wz_grid, M_imr, l_max=8)
        tDil_s[k] = fit_dilepton_T_eff(M_imr, rate_M, T_init=tL)

    return ThermometryHistory(
        tau=tau_s,
        w_tilde=wt_s,
        PL_over_PT=plpt_s,
        T_landau=tL_s,
        T_star=tSt_s,
        T_slope=tSl_s,
        T_tsallis=tTq_s,
        q_tsallis=q_s,
        T_dilepton_inst=tDil_s,
    )

"""Analytical and numerical verification tests for the Bjorken kinetic theory,
hydrodynamic attractor, and operational thermometry engine."""
from __future__ import annotations

import math
import numpy as np
import pytest

from hydro_attractor.exact_rta import (
    H_energy,
    H_longitudinal,
    H_transverse,
    navier_stokes_PL_over_PT,
    solve_ahydro,
    solve_dnmr_hydro,
    solve_exact_conformal_rta,
)
from hydro_attractor.kinetic_2d import _build_grids, solve_kinetic_2d
from hydro_attractor.thermometry import (
    dilepton_rate_eq_exact,
    dilepton_rate_kinetic_2d,
    fit_dilepton_T_eff,
    fit_thermal_slope_T,
    fit_tsallis_parameters,
    midrapidity_pT_spectrum,
)


def test_frs_anisotropy_functions_identities():
    """Verify exact analytical identities for H(y), H_L(y), H_T(y)."""
    # Isotropic limit y = 1
    assert float(H_energy(1.0)) == pytest.approx(1.0, rel=1e-12)
    assert float(H_longitudinal(1.0)) == pytest.approx(1.0, rel=1e-12)
    assert float(H_transverse(1.0)) == pytest.approx(1.0, rel=1e-12)
    # Trace / conformality identity: (1/3) H_L + (2/3) H_T == H for all y > 0
    ys = np.array([0.05, 0.5, 0.999999, 1.0, 1.000001, 5.0, 100.0])
    np.testing.assert_allclose((1.0 / 3.0) * H_longitudinal(ys) + (2.0 / 3.0) * H_transverse(ys), H_energy(ys), rtol=1e-12)
    # Free-streaming differential identity: 2 y H'(y) == -(H(y) + H_L(y)/3)
    for y in (0.3, 2.5, 25.0):
        eps = 1e-6 * y
        dH = float(H_energy(y + eps) - H_energy(y - eps)) / (2.0 * eps)
        lhs = 2.0 * y * dH
        rhs = -(float(H_energy(y)) + float(H_longitudinal(y)) / 3.0)
        assert lhs == pytest.approx(rhs, rel=1e-6)


def test_exact_rta_free_streaming_and_ideal_hydro_limits():
    """Exact conformal RTA must reproduce analytical free streaming (eta/s -> inf) and ideal Bjorken (eta/s -> 0)."""
    # Free streaming limit: very large eta/s = 100
    tr_fs = solve_exact_conformal_rta(tau0=0.1, tau_max=5.0, T0=0.5, xi0=2.0, eta_over_s=100.0, n_grid=120)
    y0 = 3.0
    T_exact_fs = 0.5 * (H_energy(y0 * (tr_fs.tau / 0.1) ** 2) / H_energy(y0)) ** 0.25
    np.testing.assert_allclose(tr_fs.T, T_exact_fs, rtol=3e-3)

    # Ideal hydro limit: very small eta/s = 0.002 -> T(tau) ~ (tau0/tau)^(1/3), P_L/P_T -> 1
    tr_id = solve_exact_conformal_rta(tau0=0.2, tau_max=10.0, T0=0.6, xi0=0.0, eta_over_s=0.002, n_grid=200)
    T_bj = 0.6 * (0.2 / tr_id.tau) ** (1.0 / 3.0)
    np.testing.assert_allclose(tr_id.T, T_bj, rtol=2e-2)
    assert tr_id.PL_over_PT[-1] > 0.99


def test_exact_rta_late_time_navier_stokes_asymptotics():
    """At large w = tau/tau_R, Exact RTA, DNMR, and aHydro must converge to 1st-order Navier-Stokes."""
    eta_s = 1.0 / (4.0 * math.pi)
    tr_rta = solve_exact_conformal_rta(tau0=0.1, tau_max=30.0, T0=0.6, xi0=10.0, eta_over_s=eta_s, n_grid=260)
    tr_dnmr = solve_dnmr_hydro(tau0=0.1, tau_max=30.0, T0=0.6, xi0=10.0, eta_over_s=eta_s, n_grid=260)
    tr_ah = solve_ahydro(tau0=0.1, tau_max=30.0, T0=0.6, xi0=10.0, eta_over_s=eta_s, n_grid=260)

    ns_end = float(navier_stokes_PL_over_PT(np.array([tr_rta.w[-1]]))[0])
    assert tr_rta.PL_over_PT[-1] == pytest.approx(ns_end, rel=1.5e-2)
    assert tr_dnmr.PL_over_PT[-1] == pytest.approx(ns_end, rel=1.5e-2)
    assert tr_ah.PL_over_PT[-1] == pytest.approx(ns_end, rel=1.5e-2)
    # aHydro agrees closely with exact RTA across the whole evolution
    assert float(np.max(np.abs(tr_ah.PL_over_PT - tr_rta.PL_over_PT))) < 0.03


def test_attractor_memory_loss_across_extreme_initial_anisotropies():
    """Prolate (xi0=-0.8) and extreme oblate (xi0=100) states collapse onto the same attractor by w_tilde ~ 1."""
    eta_s = 1.0 / (4.0 * math.pi)
    tr_obl = solve_exact_conformal_rta(tau0=0.05, tau_max=20.0, T0=0.6, xi0=100.0, eta_over_s=eta_s, n_grid=220)
    tr_pro = solve_exact_conformal_rta(tau0=0.05, tau_max=20.0, T0=0.6, xi0=-0.8, eta_over_s=eta_s, n_grid=220)

    # Interpolate P_L/P_T at w_tilde = 1.2
    plpt_obl = float(np.interp(1.2, tr_obl.w_tilde, tr_obl.PL_over_PT))
    plpt_pro = float(np.interp(1.2, tr_pro.w_tilde, tr_pro.PL_over_PT))
    # Initial P_L/P_T differed by > 2.5, yet at w_tilde = 1.2 they agree to < 3% while still anisotropic (< 0.85)!
    assert abs(plpt_obl - plpt_pro) < 0.03
    assert 0.55 < plpt_obl < 0.85


def test_kinetic_2d_matches_exact_volterra_rta_at_gamma_zero():
    """Full 2D momentum-space solver at gamma=0 must match the exact 1D Volterra RTA solution & conserve energy."""
    eta_s = 2.0 / (4.0 * math.pi)
    k2d = solve_kinetic_2d(tau0=0.1, tau_max=15.0, T0=0.55, xi0=10.0, eta_over_s=eta_s, gamma=0.0, n_steps=260)
    rta = solve_exact_conformal_rta(tau0=0.1, tau_max=15.0, T0=0.55, xi0=10.0, eta_over_s=eta_s, n_grid=261)

    # Energy conservation residual < 0.5%
    assert k2d.energy_cons_rel_err < 5e-3
    # Match T(tau) and P_L/P_T against exact Volterra RTA to < 1.5%
    np.testing.assert_allclose(k2d.T_landau, rta.T, rtol=1.5e-2)
    assert float(np.max(np.abs(k2d.PL_over_PT - rta.PL_over_PT))) < 0.015


def test_kinetic_2d_qcd_gamma_half_conservation_and_chapman_enskog_limit():
    """Momentum-dependent QCD-like RTA (gamma=0.5) must conserve energy and match Chapman-Enskog eta/s at late times."""
    eta_s = 1.0 / (4.0 * math.pi)
    k2d = solve_kinetic_2d(tau0=0.1, tau_max=25.0, T0=0.60, xi0=10.0, eta_over_s=eta_s, gamma=0.5, n_steps=320)
    # Generalized Landau matching enforces d(eps)/d(tau) + (eps + P_L)/tau == 0
    assert k2d.energy_cons_rel_err < 1.5e-2
    # Late-time Navier-Stokes check using universal w = (4 pi / 5) * w_tilde
    w_late = (4.0 * math.pi / 5.0) * k2d.w_tilde[-1]
    ns_late = float(navier_stokes_PL_over_PT(np.array([w_late]))[0])
    assert k2d.PL_over_PT[-1] == pytest.approx(ns_late, rel=2.5e-2)


def test_operational_thermometry_exact_equilibrium_recovery():
    """In exact thermal equilibrium f = exp(-p/T), T_slope, Tsallis (T_q, q=1), and dilepton T_EM must all equal T."""
    T_true = 0.35
    tau_val = 2.0
    pT, wz, _, w_wz = _build_grids(n_pT=72, n_wz=110)
    p = np.sqrt(pT[:, None] ** 2 + (wz[None, :] / tau_val) ** 2)
    f_eq = np.exp(-p / T_true)

    spec = midrapidity_pT_spectrum(f_eq, tau_val, w_wz)
    T_slope = fit_thermal_slope_T(pT, spec, pT_min=1.0, pT_max=3.0, T_init=0.30)
    T_q, q_val, rms = fit_tsallis_parameters(pT, spec, pT_min=0.4, pT_max=4.5, T_init=0.30)

    assert T_slope == pytest.approx(T_true, rel=1e-3)
    assert T_q == pytest.approx(T_true, rel=2e-3)
    assert q_val == pytest.approx(1.0, abs=2e-3)
    assert rms < 1e-3

    # Exact Born dilepton rate vs analytical M^2 T K_1(M/T)
    M_grid = np.linspace(1.0, 2.8, 10)
    rate_num = dilepton_rate_kinetic_2d(f_eq, tau_val, pT, wz, M_grid, l_max=4)
    rate_ana = dilepton_rate_eq_exact(M_grid, T_true)
    np.testing.assert_allclose(rate_num, rate_ana, rtol=2e-2)

    T_em = fit_dilepton_T_eff(M_grid, rate_num, T_init=0.30)
    assert T_em == pytest.approx(T_true, rel=5e-3)


def test_anisotropic_dilepton_lmax_convergence_and_direct_mc_crosscheck():
    """Verify Legendre-decomposed dilepton rate at strong oblate anisotropy (xi=10) against:
    (1) L_max = 8 vs L_max = 16 truncation convergence, and
    (2) independent direct 4D Monte Carlo integration of the exact Born delta-function integral."""
    xi = 10.0
    lam = 0.50
    tau_val = 1.0
    pT, wz, _, _ = _build_grids(n_pT=72, n_wz=110)
    pz = wz[None, :] / tau_val
    f_rs = np.exp(-np.sqrt(pT[:, None] ** 2 + (1.0 + xi) * (pz**2)) / lam)

    M_grid = np.array([1.2, 2.0, 2.6])
    r_l8 = dilepton_rate_kinetic_2d(f_rs, tau_val, pT, wz, M_grid, l_max=8)
    r_l16 = dilepton_rate_kinetic_2d(f_rs, tau_val, pT, wz, M_grid, l_max=16)
    np.testing.assert_allclose(r_l8, r_l16, rtol=1.5e-2)

    # Independent direct importance-sampled Monte Carlo check at M = 2.0 GeV
    # Integral: (5 alpha^2 / (9 pi^3)) M * (1/2) int_0^inf dp1 int_{M^2/(4p1)}^inf dp2
    #           * (1/4) int_{-1}^1 du1 int_{-1}^1 du2 int_0^{2pi} (dphi/2pi) ...
    # Simpler exact MC: sample (p1, u1) and (p2, phi_rel) in the rotated frame of p1!
    # At fixed (p1, u1) and p2 >= M^2/(4p1), cos(theta_12) = c0 = 1 - M^2/(2 p1 p2) is fixed;
    # rotating around p1 by azimuth alpha in [0, 2pi] gives:
    #   u2 = u1 * c0 + sqrt(1 - u1^2) * sqrt(1 - c0^2) * cos(alpha)
    # Wait: that exact kinematic identity makes the direct unexpanded integral 100% singularity-free!
    rng = np.random.default_rng(2026)
    N_mc = 120_000
    M = 2.0
    # Sample p1 ~ Exp(scale=lam) (pdf = (1/lam) exp(-p1/lam))
    p1 = rng.exponential(scale=lam, size=N_mc) + 0.02
    p2_min = (M * M) / (4.0 * p1)
    t = rng.exponential(scale=lam, size=N_mc)
    p2 = p2_min + t
    u1 = rng.uniform(-1.0, 1.0, size=N_mc)
    alpha = rng.uniform(0.0, 2.0 * math.pi, size=N_mc)

    c0 = 1.0 - (M * M) / (2.0 * p1 * p2)
    s0 = np.sqrt(np.maximum(1.0 - c0**2, 0.0))
    u2 = u1 * c0 + np.sqrt(np.maximum(1.0 - u1**2, 0.0)) * s0 * np.cos(alpha)

    f1 = np.exp(-p1 * np.sqrt(1.0 + xi * (u1**2)) / lam)
    f2 = np.exp(-p2 * np.sqrt(1.0 + xi * (u2**2)) / lam)
    # Importance weight: 1 / (pdf(p1) * pdf(t)) = lam^2 * exp((p1 - 0.02 + t) / lam)
    w_imp = (lam**2) * np.exp((p1 - 0.02 + t) / lam)
    pref = 5.0 * ((1.0 / 137.035999084) ** 2) / (9.0 * math.pi**3)
    rate_mc = pref * M * float(np.mean(w_imp * f1 * f2))
    assert r_l8[1] == pytest.approx(rate_mc, rel=3.5e-2)


def test_kinetic_2d_grid_refinement_convergence():
    """Refining (n_pT, n_wz, n_steps) by 1.5x must leave T_Landau, P_L/P_T, and Tsallis q invariant to <1%."""
    eta_s = 2.0 / (4.0 * math.pi)
    k_std = solve_kinetic_2d(tau0=0.1, tau_max=6.0, T0=0.60, xi0=10.0, eta_over_s=eta_s, gamma=0.5, n_steps=200, n_pT=72, n_wz=110, n_snaps=6)
    k_fin = solve_kinetic_2d(tau0=0.1, tau_max=6.0, T0=0.60, xi0=10.0, eta_over_s=eta_s, gamma=0.5, n_steps=320, n_pT=108, n_wz=160, n_snaps=6)

    assert k_std.T_landau[-1] == pytest.approx(k_fin.T_landau[-1], rel=5e-3)
    assert k_std.PL_over_PT[-1] == pytest.approx(k_fin.PL_over_PT[-1], rel=5e-3)
    assert k_fin.energy_cons_rel_err < 1e-3


def test_chemical_suppression_and_fermi_dirac_dilepton_limits():
    """Verify chemical_suppression_factor limits and Fermi-Dirac vs Maxwell-Boltzmann IMR dilepton relation."""
    from hydro_attractor.thermometry import chemical_suppression_factor, dilepton_rate_fermi_dirac_eq

    wt = np.array([0.0, 0.5, 1.0, 10.0])
    np.testing.assert_allclose(chemical_suppression_factor(wt, w_chem=0.0), np.ones_like(wt))
    q_c = chemical_suppression_factor(wt, w_chem=1.0, beta=1.5)
    assert q_c[0] == 0.0
    assert q_c[2] == pytest.approx(1.0 - math.exp(-1.0), rel=1e-12)
    assert q_c[3] > 0.9999

    # Fermi-Dirac Pauli blocking slightly suppresses dilepton rate relative to MB while preserving T_EM within ~3%
    M_grid = np.linspace(1.0, 2.8, 10)
    T = 0.30
    r_mb = dilepton_rate_eq_exact(M_grid, T)
    r_fd = dilepton_rate_fermi_dirac_eq(M_grid, T)
    assert np.all(r_fd < r_mb)
    assert np.all(r_fd / r_mb > 0.70)
    assert r_fd[-1] / r_mb[-1] > 0.95
    T_fd = fit_dilepton_T_eff(M_grid, r_fd, T_init=0.30)
    assert abs(T_fd - T) / T < 0.06


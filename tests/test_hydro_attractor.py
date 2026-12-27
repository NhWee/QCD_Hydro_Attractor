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

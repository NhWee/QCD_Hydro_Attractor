"""Experiment 5: PRD-Referee Verification, Universality, and Chemical-Equilibration Audit.

Audits four critical physics & numerical axes:
  1. Universal collapse of emergent Tsallis q(w_tilde) & T_slope/T_Landau across
     viscosity 4pi*eta/s in {1, 2, 3} and initial anisotropy xi0 in {0, 10, 100} (QCD-like gamma=0.5).
  2. Quark chemical equilibration (Kurkela-Mazeliauskas / Coquet et al., w_chem in {0.0, 0.5, 1.0, 1.5})
     impact on IMR dilepton T_EM and pre-equilibrium yield fraction at M = 2 GeV.
  3. Quantum statistics (Fermi-Dirac vs Maxwell-Boltzmann) shift on IMR dilepton T_EM.
  4. Anisotropic (xi=10) Legendre L_max convergence (4, 8, 12, 16) & 2D grid-refinement convergence.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hydro_attractor.kinetic_2d import _build_grids, solve_kinetic_2d
from hydro_attractor.thermometry import (
    chemical_suppression_factor,
    dilepton_rate_eq_exact,
    dilepton_rate_fermi_dirac_eq,
    dilepton_rate_kinetic_2d,
    extract_thermometry_history,
    fit_dilepton_T_eff,
    fit_tsallis_parameters,
    midrapidity_pT_spectrum,
)


def main():
    t0 = time.time()
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    M_imr = np.linspace(1.0, 2.8, 12)

    print("=== AUDIT 1: Universality of Emergent Tsallis q(w_tilde) across eta/s and xi0 (gamma=0.5) ===")
    univ_runs = {}
    configs = [
        ("eta1_xi10", 1, 10.0, 0.05, 12.0),
        ("eta2_xi10", 2, 10.0, 0.10, 18.0),
        ("eta3_xi10", 3, 10.0, 0.15, 25.0),
        ("eta2_xi0", 2, 0.0, 0.10, 18.0),
        ("eta2_xi100", 2, 100.0, 0.10, 18.0),
    ]
    base_k2 = None
    base_hist = None
    for key, mult, xi0, tau0, tau_max in configs:
        eta_val = mult / (4.0 * math.pi)
        k2 = solve_kinetic_2d(
            tau0=tau0, tau_max=tau_max, T0=0.65, xi0=xi0, eta_over_s=eta_val,
            gamma=0.5, n_steps=280, n_pT=72, n_wz=110, n_snaps=20,
        )
        # Fast thermometry (skip dilepton on non-baseline runs to save time, compute full on baseline)
        if key == "eta2_xi10":
            hist = extract_thermometry_history(k2, M_imr=M_imr)
            base_k2 = k2
            base_hist = hist
            wt = hist.w_tilde
            q_arr = hist.q_tsallis
            tsl_ratio = hist.T_slope / hist.T_landau
        else:
            wt = np.array([float(k2.w_tilde[i]) for i in k2.snap_indices])
            q_arr = np.empty(len(k2.snap_indices))
            tsl_ratio = np.empty(len(k2.snap_indices))
            for k_s, idx in enumerate(k2.snap_indices):
                tau_v = float(k2.tau[idx])
                tL = float(k2.T_landau[idx])
                spec = midrapidity_pT_spectrum(k2.snap_f[k_s], tau_v, k2.w_wz)
                _, qv, _ = fit_tsallis_parameters(k2.pT_grid, spec, pT_min=1.0 * tL, pT_max=11.0 * tL, T_init=tL)
                q_arr[k_s] = qv
                from hydro_attractor.thermometry import fit_thermal_slope_T
                tsl_ratio[k_s] = fit_thermal_slope_T(k2.pT_grid, spec, pT_min=2.5 * tL, pT_max=7.5 * tL, T_init=tL) / tL

        q_w1 = float(np.interp(1.0, wt, q_arr))
        q_w2 = float(np.interp(2.0, wt, q_arr))
        r_w1 = float(np.interp(1.0, wt, tsl_ratio))
        univ_runs[key] = {
            "eta_4pi": mult,
            "xi0": xi0,
            "w_tilde": wt.tolist(),
            "q_tsallis": q_arr.tolist(),
            "T_slope_over_T_landau": tsl_ratio.tolist(),
            "q_at_w1": q_w1,
            "q_at_w2": q_w2,
            "Tsl_ratio_at_w1": r_w1,
        }
        print(f"  {key:12s} | q(w~=1.0)={q_w1:.4f} | q(w~=2.0)={q_w2:.4f} | T_sl/T_L(w~=1.0)={r_w1:.3f}")

    print("\n=== AUDIT 2: Quark Chemical Equilibration Impact on IMR Dilepton Thermometry ===")
    # Precompute instantaneous unweighted dilepton rates at every snapshot of base_k2
    tau_snaps = base_hist.tau
    rates_snaps = [
        dilepton_rate_kinetic_2d(base_k2.snap_f[k_s], float(tau_snaps[k_s]), base_k2.pT_grid, base_k2.wz_grid, M_imr, l_max=8)
        for k_s in range(len(tau_snaps))
    ]
    T_fo = 0.155
    chem_audit = {}
    for w_chem in (0.0, 0.5, 1.0, 1.5):
        y_tot = np.zeros_like(M_imr)
        y_pre = np.zeros_like(M_imr)
        y_hyd = np.zeros_like(M_imr)
        for k_s in range(len(tau_snaps) - 1):
            tL_mid = 0.5 * (base_hist.T_landau[k_s] + base_hist.T_landau[k_s + 1])
            if tL_mid < T_fo:
                continue
            dt = float(tau_snaps[k_s + 1] - tau_snaps[k_s])
            tau_mid = 0.5 * float(tau_snaps[k_s] + tau_snaps[k_s + 1])
            q_a = float(chemical_suppression_factor(base_hist.w_tilde[k_s], w_chem=w_chem, beta=1.5))
            q_b = float(chemical_suppression_factor(base_hist.w_tilde[k_s + 1], w_chem=w_chem, beta=1.5))
            # Born q-qbar rate scales as q_chem^2
            dY = 0.5 * ((q_a**2) * rates_snaps[k_s] + (q_b**2) * rates_snaps[k_s + 1]) * tau_mid * dt
            y_tot += dY
            wt_mid = 0.5 * (base_hist.w_tilde[k_s] + base_hist.w_tilde[k_s + 1])
            if wt_mid < 1.0:
                y_pre += dY
            else:
                y_hyd += dY
        T_tot = fit_dilepton_T_eff(M_imr, y_tot, T_init=0.30)
        T_pre = fit_dilepton_T_eff(M_imr, y_pre, T_init=0.40) if np.all(y_pre > 0) else 0.0
        T_hyd = fit_dilepton_T_eff(M_imr, y_hyd, T_init=0.25) if np.all(y_hyd > 0) else 0.0
        frac_2 = float(y_pre[6] / max(y_tot[6], 1e-30))
        chem_audit[f"wchem_{w_chem:.1f}"] = {
            "w_chem": w_chem,
            "T_em_total_MeV": 1e3 * T_tot,
            "T_em_preeq_MeV": 1e3 * T_pre,
            "T_em_hydro_MeV": 1e3 * T_hyd,
            "preeq_fraction_at_2GeV": frac_2,
            "yield_total": y_tot.tolist(),
        }
        print(
            f"  w_chem={w_chem:.1f}: T_EM_tot={1e3*T_tot:.1f} MeV (pre: {1e3*T_pre:.1f}, hyd: {1e3*T_hyd:.1f}), "
            f"pre-eq share at 2 GeV = {100*frac_2:.1f}%"
        )

    print("\n=== AUDIT 3: Quantum Statistics (Fermi-Dirac vs Maxwell-Boltzmann) on IMR Dileptons ===")
    fd_audit = []
    for T_val in (0.25, 0.35, 0.45):
        r_mb = dilepton_rate_eq_exact(M_imr, T_val)
        r_fd = dilepton_rate_fermi_dirac_eq(M_imr, T_val)
        T_fd = fit_dilepton_T_eff(M_imr, r_fd, T_init=T_val)
        shift_pct = 100.0 * (T_fd - T_val) / T_val
        rate_ratio_2GeV = float(r_fd[6] / r_mb[6])
        fd_audit.append({
            "T_true_MeV": 1e3 * T_val,
            "T_FD_MeV": 1e3 * T_fd,
            "T_shift_pct": shift_pct,
            "rate_FD_over_MB_at_2GeV": rate_ratio_2GeV,
        })
        print(f"  T={1e3*T_val:.0f} MeV: T_FD={1e3*T_fd:.1f} MeV ({shift_pct:+.2f}%), rate_FD/MB(2 GeV)={rate_ratio_2GeV:.4f}")

    print("\n=== AUDIT 4: Anisotropic (xi=10) L_max Convergence & 2D Grid Refinement ===")
    pT, wz, _, _ = _build_grids(n_pT=72, n_wz=110)
    f_rs = np.exp(-np.sqrt(pT[:, None] ** 2 + 11.0 * (wz[None, :] ** 2)) / 0.50)
    M_chk = np.array([1.2, 2.0, 2.6])
    r16 = dilepton_rate_kinetic_2d(f_rs, 1.0, pT, wz, M_chk, l_max=16)
    lmax_conv = {}
    for lm in (4, 8, 12, 16):
        rl = dilepton_rate_kinetic_2d(f_rs, 1.0, pT, wz, M_chk, l_max=lm)
        rel_max = float(np.max(np.abs(rl - r16) / r16))
        lmax_conv[f"L{lm}"] = {"max_rel_diff_vs_L16": rel_max}
        print(f"  Anisotropic xi=10 dilepton L_max={lm:2d} vs L_max=16: max rel diff = {100*rel_max:.3f}%")

    # 2D Grid refinement check
    k_fin = solve_kinetic_2d(
        tau0=0.10, tau_max=18.0, T0=0.65, xi0=10.0, eta_over_s=2.0 / (4.0 * math.pi),
        gamma=0.5, n_steps=450, n_pT=108, n_wz=160, n_snaps=10,
    )
    rel_T = abs(float(k_fin.T_landau[-1]) - float(base_k2.T_landau[-1])) / float(k_fin.T_landau[-1])
    rel_plpt = abs(float(k_fin.PL_over_PT[-1]) - float(base_k2.PL_over_PT[-1])) / float(k_fin.PL_over_PT[-1])
    grid_conv = {
        "std_grid": "72x110, 280 steps",
        "fine_grid": "108x160, 450 steps",
        "rel_diff_T_end": rel_T,
        "rel_diff_PLPT_end": rel_plpt,
        "fine_cons_err": k_fin.energy_cons_rel_err,
    }
    print(f"  2D Grid refinement (72x110 -> 108x160): dT/T={100*rel_T:.3f}%, d(PL/PT)={100*rel_plpt:.3f}%, cons_err={k_fin.energy_cons_rel_err:.5f}")

    payload = {
        "audit1_universality": univ_runs,
        "audit2_chemical_equilibration": chem_audit,
        "audit3_fermi_dirac": fd_audit,
        "audit4_lmax_and_grid": {
            "lmax_convergence_xi10": lmax_conv,
            "grid_refinement": grid_conv,
        },
        "M_imr": M_imr.tolist(),
    }
    out_path = out_dir / "exp5_verification_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved verification audit to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

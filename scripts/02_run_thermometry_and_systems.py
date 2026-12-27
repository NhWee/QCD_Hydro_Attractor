"""Experiments 3 & 4:
  - Exp 3: Operational Thermometry in Non-Equilibrium QCD (Landau T vs p_T-slope T vs Tsallis (T_q, q)
           vs Kinetic Dilepton Emission T_EM) for conformal RTA (gamma=0) and QCD-like EKT (gamma=0.5).
  - Exp 4: Small Systems (pp, p-Pb) vs Large Systems (Pb-Pb) mapping onto the universal attractor w_tilde(tau),
           explaining hydrodynamic initialization tau_0 and pre-equilibrium freeze-out.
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

from hydro_attractor.exact_rta import HBAR_C, solve_exact_conformal_rta
from hydro_attractor.kinetic_2d import solve_kinetic_2d
from hydro_attractor.thermometry import (
    dilepton_rate_kinetic_2d,
    extract_thermometry_history,
    fit_dilepton_T_eff,
    midrapidity_pT_spectrum,
)


def main():
    t0 = time.time()
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    eta_qgp = 2.0 / (4.0 * math.pi)  # realistic QGP eta/s = 2/(4pi) ~= 0.159
    M_imr = np.linspace(1.0, 2.8, 12)

    print("=== EXPERIMENT 3: Operational Thermometry (Landau vs Slope vs Tsallis vs Dilepton) ===")
    thermo_results = {}
    for gam, tag in ((0.0, "conformal_gamma0"), (0.5, "qcd_gamma05")):
        k2 = solve_kinetic_2d(
            tau0=0.10,
            tau_max=18.0,
            T0=0.65,
            xi0=10.0,
            eta_over_s=eta_qgp,
            gamma=gam,
            n_steps=300,
            n_pT=72,
            n_wz=110,
            n_snaps=22,
        )
        hist = extract_thermometry_history(k2, M_imr=M_imr)

        # Compute time-integrated IMR dilepton yield from tau0 to freeze-out T_fo = 0.155 GeV
        # Split into pre-equilibrium (w_tilde < 1.0) and hydrodynamic (w_tilde >= 1.0) stages!
        T_fo = 0.155
        yield_total = np.zeros_like(M_imr)
        yield_preeq = np.zeros_like(M_imr)
        yield_hydro = np.zeros_like(M_imr)

        tau_snaps = hist.tau
        for k_s in range(len(tau_snaps) - 1):
            t_a, t_b = float(tau_snaps[k_s]), float(tau_snaps[k_s + 1])
            tL_mid = 0.5 * (hist.T_landau[k_s] + hist.T_landau[k_s + 1])
            if tL_mid < T_fo:
                continue
            dt = t_b - t_a
            tau_mid = 0.5 * (t_a + t_b)
            # Midpoint trapezoidal average of rate
            r_a = dilepton_rate_kinetic_2d(k2.snap_f[k_s], t_a, k2.pT_grid, k2.wz_grid, M_imr, l_max=8)
            r_b = dilepton_rate_kinetic_2d(k2.snap_f[k_s + 1], t_b, k2.pT_grid, k2.wz_grid, M_imr, l_max=8)
            dY = 0.5 * (r_a + r_b) * tau_mid * dt  # dN / (d^2x_T d eta_s dM) [GeV^3 * fm^2]
            yield_total += dY
            wt_mid = 0.5 * (hist.w_tilde[k_s] + hist.w_tilde[k_s + 1])
            if wt_mid < 1.0:
                yield_preeq += dY
            else:
                yield_hydro += dY

        T_em_tot = fit_dilepton_T_eff(M_imr, yield_total, T_init=0.35)
        T_em_pre = fit_dilepton_T_eff(M_imr, yield_preeq, T_init=0.45) if np.all(yield_preeq > 0) else 0.0
        T_em_hyd = fit_dilepton_T_eff(M_imr, yield_hydro, T_init=0.25) if np.all(yield_hydro > 0) else 0.0
        frac_pre_2GeV = float(yield_preeq[6] / max(yield_total[6], 1e-30))  # at M ~= 2.0 GeV

        # Save a representative early non-equilibrium spectrum (w_tilde ~= 0.35) and late hydro spectrum (w_tilde ~= 2.5)
        idx_early = int(np.argmin(np.abs(hist.w_tilde - 0.35)))
        idx_late = int(np.argmin(np.abs(hist.w_tilde - 2.5)))
        spec_early = midrapidity_pT_spectrum(k2.snap_f[idx_early], float(hist.tau[idx_early]), k2.w_wz)
        spec_late = midrapidity_pT_spectrum(k2.snap_f[idx_late], float(hist.tau[idx_late]), k2.w_wz)

        thermo_results[tag] = {
            "gamma": gam,
            "eta_over_s": eta_qgp,
            "energy_cons_rel_err": k2.energy_cons_rel_err,
            "tau": hist.tau.tolist(),
            "w_tilde": hist.w_tilde.tolist(),
            "PL_over_PT": hist.PL_over_PT.tolist(),
            "T_landau": hist.T_landau.tolist(),
            "T_star": hist.T_star.tolist(),
            "T_slope": hist.T_slope.tolist(),
            "T_tsallis": hist.T_tsallis.tolist(),
            "q_tsallis": hist.q_tsallis.tolist(),
            "T_dilepton_inst": hist.T_dilepton_inst.tolist(),
            "dilepton_integrated": {
                "M_imr": M_imr.tolist(),
                "yield_total": yield_total.tolist(),
                "yield_preeq": yield_preeq.tolist(),
                "yield_hydro": yield_hydro.tolist(),
                "T_em_total_GeV": T_em_tot,
                "T_em_preeq_GeV": T_em_pre,
                "T_em_hydro_GeV": T_em_hyd,
                "preeq_fraction_at_2GeV": frac_pre_2GeV,
            },
            "example_spectra": {
                "pT": k2.pT_grid.tolist(),
                "early_w_tilde": float(hist.w_tilde[idx_early]),
                "early_T_landau": float(hist.T_landau[idx_early]),
                "early_q": float(hist.q_tsallis[idx_early]),
                "early_spec": spec_early.tolist(),
                "late_w_tilde": float(hist.w_tilde[idx_late]),
                "late_T_landau": float(hist.T_landau[idx_late]),
                "late_q": float(hist.q_tsallis[idx_late]),
                "late_spec": spec_late.tolist(),
            },
        }
        print(
            f"  [{tag}] cons_err={k2.energy_cons_rel_err:.4f} | "
            f"early(w~={hist.w_tilde[idx_early]:.2f}): T_sl/T_L={hist.T_slope[idx_early]/hist.T_landau[idx_early]:.3f}, "
            f"q={hist.q_tsallis[idx_early]:.3f}, T_dil/T_L={hist.T_dilepton_inst[idx_early]/hist.T_landau[idx_early]:.3f}"
        )
        print(
            f"  [{tag}] late (w~={hist.w_tilde[idx_late]:.2f}): T_sl/T_L={hist.T_slope[idx_late]/hist.T_landau[idx_late]:.3f}, "
            f"q={hist.q_tsallis[idx_late]:.3f}, T_dil/T_L={hist.T_dilepton_inst[idx_late]/hist.T_landau[idx_late]:.3f}"
        )
        print(
            f"  [{tag}] Time-integrated IMR dilepton: T_EM_tot={1e3*T_em_tot:.1f} MeV "
            f"(pre-eq: {1e3*T_em_pre:.1f} MeV, hydro: {1e3*T_em_hyd:.1f} MeV, pre-eq frac at 2 GeV = {100*frac_pre_2GeV:.1f}%)"
        )

    print("\n=== EXPERIMENT 4: Small Systems (pp, p-Pb) vs Large Systems (Pb-Pb) ===")
    # Map realistic LHC 5.02 TeV multiplicities dN_ch/deta and transverse radii R_T onto Bjorken initial T0 at tau0=0.1 fm/c
    # Standard entropy relation: dS/deta = (S/N_ch) * dN_ch/deta with S/N_ch ~= 7.2,
    # s(T) = (4 pi^2 / 90) * nu_eff * T^3 (nu_eff = 40 for 3-flavor QGP), A_T = pi R_T^2
    # => (tau T^3)_inf = (7.2 * dN_ch/deta * hbar_c^3) / (pi * R_T^2 * (4 pi^2 / 90) * 40)
    nu_eff = 40.0
    s_coeff = (4.0 * math.pi**2 / 90.0) * nu_eff  # s / T^3
    systems_spec = [
        ("pp_HM", "High-mult. pp", 25.0, 1.0),
        ("pPb_cent", "Central p-Pb", 60.0, 1.6),
        ("PbPb_periph", "Periph. Pb-Pb (50-60%)", 200.0, 3.2),
        ("PbPb_cent", "Central Pb-Pb (0-5%)", 1950.0, 6.5),
    ]
    # Also interpolate q(w_tilde) and T_slope/T_L(w_tilde) from our QCD-like gamma=0.5 run!
    qcd_h = thermo_results["qcd_gamma05"]
    wt_qcd = np.array(qcd_h["w_tilde"])
    q_qcd = np.array(qcd_h["q_tsallis"])
    tsl_ratio_qcd = np.array(qcd_h["T_slope"]) / np.array(qcd_h["T_landau"])

    systems_out = {}
    for key, name, dN_deta, R_T in systems_spec:
        area = math.pi * (R_T**2)
        tau_T3_target = (7.2 * dN_deta * (HBAR_C**3)) / (area * s_coeff)  # [fm * GeV^3]
        # Calibrate T0 at tau0=0.1 fm/c (xi0=10, eta/s=2/4pi) so late-time (tau T^3)_inf matches dN_ch/deta
        T0_guess = (tau_T3_target / (0.1 * 1.35)) ** (1.0 / 3.0)
        tr = solve_exact_conformal_rta(tau0=0.1, tau_max=30.0, T0=T0_guess, xi0=10.0, eta_over_s=eta_qgp, n_grid=240)
        e_tau43 = (tr.T**4) * (tr.tau ** (4.0 / 3.0))
        c_inf = float(e_tau43[-1] / (1.0 - 2.0 / (3.0 * math.pi * tr.w_tilde[-1])))
        tau_T3_actual = c_inf**0.75
        # Scale T0 once (exact conformal scaling: T -> alpha T keeps w_tilde shifted smoothly; refine twice)
        T0_cal = T0_guess * (tau_T3_target / tau_T3_actual) ** (1.0 / 3.0)
        tr = solve_exact_conformal_rta(tau0=0.1, tau_max=30.0, T0=T0_cal, xi0=10.0, eta_over_s=eta_qgp, n_grid=260)

        # Freeze-out time tau_fo where T = 0.155 GeV (or R_T for 3D transverse expansion cutoff tau_max_3D ~= R_T)
        idx_fo = int(np.argmax(tr.T <= 0.155))
        tau_fo = float(tr.tau[idx_fo]) if tr.T[idx_fo] <= 0.155 else float(tr.tau[-1])
        tau_eff_life = min(tau_fo, R_T)  # 3D transverse rarefaction time ~ R_T

        wt_06 = float(np.interp(0.6, tr.tau, tr.w_tilde))
        plpt_06 = float(np.interp(0.6, tr.tau, tr.PL_over_PT))
        T_06 = float(np.interp(0.6, tr.tau, tr.T))
        wt_life = float(np.interp(tau_eff_life, tr.tau, tr.w_tilde))
        plpt_life = float(np.interp(tau_eff_life, tr.tau, tr.PL_over_PT))
        q_06 = float(np.interp(wt_06, wt_qcd, q_qcd))
        tsl_06 = float(np.interp(wt_06, wt_qcd, tsl_ratio_qcd))

        systems_out[key] = {
            "name": name,
            "dN_ch_deta": dN_deta,
            "R_T_fm": R_T,
            "T0_at_01fm_GeV": float(T0_cal),
            "tau": tr.tau.tolist(),
            "T": tr.T.tolist(),
            "w_tilde": tr.w_tilde.tolist(),
            "PL_over_PT": tr.PL_over_PT.tolist(),
            "at_tau06": {
                "T_GeV": T_06,
                "w_tilde": wt_06,
                "PL_over_PT": plpt_06,
                "q_tsallis_qcd": q_06,
                "T_slope_over_T_landau": tsl_06,
            },
            "tau_fo_1D_fm": tau_fo,
            "tau_eff_3D_fm": tau_eff_life,
            "w_tilde_at_tau_eff": wt_life,
            "PL_over_PT_at_tau_eff": plpt_life,
        }
        print(
            f"  {name:24s} | T(0.1)={T0_cal:.3f} GeV | at tau=0.6 fm/c: w~={wt_06:.2f}, PL/PT={plpt_06:.2f}, "
            f"q={q_06:.3f} | at tau_eff={tau_eff_life:.2f} fm/c: w~={wt_life:.2f}, PL/PT={plpt_life:.2f}"
        )

    payload = {
        "exp3_thermometry": thermo_results,
        "exp4_systems": systems_out,
    }
    out_path = out_dir / "exp3_4_thermometry_and_systems.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Exp 3 & 4 to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

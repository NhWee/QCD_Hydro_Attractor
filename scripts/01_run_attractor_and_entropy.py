"""Experiments 1 & 2: Universal Hydrodynamic Attractor, Hydrodynamization vs Isotropization,
and Pre-Equilibrium Entropy / GMS Universal Energy Scaling.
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

from hydro_attractor.exact_rta import (
    HBAR_C,
    navier_stokes_PL_over_PT,
    solve_ahydro,
    solve_dnmr_hydro,
    solve_exact_conformal_rta,
)
from hydro_attractor.kinetic_2d import solve_kinetic_2d


def main():
    t0 = time.time()
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    eta_ref = 1.0 / (4.0 * math.pi)

    print("=== EXPERIMENT 1: Universal Hydrodynamic Attractor & Memory Loss ===")
    # 1a. Exact RTA attractor (initialized deep in the oblate early-time attractor at tau0=0.005, xi0=5000)
    attr_rta = solve_exact_conformal_rta(
        tau0=0.005, tau_max=40.0, T0=1.20, xi0=5000.0, eta_over_s=eta_ref, n_grid=340, label="Exact RTA Attractor"
    )
    # 1b. Ensemble of extreme initial conditions at tau0=0.1 fm/c, T0=0.60 GeV
    xi_ensemble = [-0.9, -0.5, 0.0, 2.0, 10.0, 100.0]
    rta_runs = {}
    for xi0 in xi_ensemble:
        tr = solve_exact_conformal_rta(
            tau0=0.08, tau_max=30.0, T0=0.60, xi0=xi0, eta_over_s=eta_ref, n_grid=260, label=f"xi0={xi0:g}"
        )
        rta_runs[f"xi0_{xi0:g}"] = {
            "xi0": xi0,
            "tau": tr.tau.tolist(),
            "T": tr.T.tolist(),
            "w_tilde": tr.w_tilde.tolist(),
            "PL_over_PT": tr.PL_over_PT.tolist(),
            "PL_over_eps": tr.PL_over_eps.tolist(),
        }

    # 1c. Compare Exact RTA vs DNMR vs aHydro vs Navier-Stokes on the attractor (xi0=100, tau0=0.02)
    attr_dnmr = solve_dnmr_hydro(tau0=0.01, tau_max=40.0, T0=1.0, xi0=1000.0, eta_over_s=eta_ref, n_grid=300)
    attr_ah = solve_ahydro(tau0=0.01, tau_max=40.0, T0=1.0, xi0=1000.0, eta_over_s=eta_ref, n_grid=300)

    # 1d. Momentum-dependent 2D kinetic attractors: gamma = 0.0, 0.5 (QCD-like), 1.0 (scalar-like)
    k2d_gammas = {}
    for gam in (0.0, 0.5, 1.0):
        k2 = solve_kinetic_2d(
            tau0=0.05, tau_max=35.0, T0=0.70, xi0=50.0, eta_over_s=eta_ref, gamma=gam, n_steps=320, n_snaps=10
        )
        k2d_gammas[f"gamma_{gam:.1f}"] = {
            "gamma": gam,
            "tau": k2.tau.tolist(),
            "T_landau": k2.T_landau.tolist(),
            "T_star": k2.T_star.tolist(),
            "w_tilde": k2.w_tilde.tolist(),
            "PL_over_PT": k2.PL_over_PT.tolist(),
            "energy_cons_rel_err": k2.energy_cons_rel_err,
        }
        print(
            f"  2D Kinetic (gamma={gam:.1f}): cons_err={k2.energy_cons_rel_err:.4f}, "
            f"PL/PT(w~=1.0)={float(np.interp(1.0, k2.w_tilde, k2.PL_over_PT)):.3f}, "
            f"PL/PT(w~=3.0)={float(np.interp(3.0, k2.w_tilde, k2.PL_over_PT)):.3f}"
        )

    # Quantify hydrodynamization scale w_tilde_hyd (envelope width < 0.05) vs isotropization w_tilde_iso (PL/PT > 0.90)
    wt_common = np.geomspace(0.15, 8.0, 400)
    plpt_interp = np.array([np.interp(wt_common, rta_runs[k]["w_tilde"], rta_runs[k]["PL_over_PT"]) for k in rta_runs])
    env_width = np.max(plpt_interp, axis=0) - np.min(plpt_interp, axis=0)
    idx_hyd = int(np.argmax(env_width < 0.05))
    wt_hyd = float(wt_common[idx_hyd])
    plpt_at_hyd = float(np.interp(wt_hyd, attr_rta.w_tilde, attr_rta.PL_over_PT))

    attr_plpt_common = np.interp(wt_common, attr_rta.w_tilde, attr_rta.PL_over_PT)
    idx_iso = int(np.argmax(attr_plpt_common > 0.90))
    wt_iso = float(wt_common[idx_iso])
    idx_iso80 = int(np.argmax(attr_plpt_common > 0.80))
    wt_iso80 = float(wt_common[idx_iso80])

    print(
        f"  Hydrodynamization (Delta PL/PT < 0.05): w_tilde_hyd = {wt_hyd:.3f} (at PL/PT = {plpt_at_hyd:.3f})"
    )
    print(
        f"  Isotropization (PL/PT > 0.80 / 0.90):   w_tilde_iso = {wt_iso80:.3f} / {wt_iso:.3f} "
        f"(ratio w_iso90 / w_hyd = {wt_iso / wt_hyd:.2f}x)"
    )

    print("\n=== EXPERIMENT 2: GMS Universal Energy/Entropy Attractor & Viscous Entropy Production ===")
    gms_curves = {}
    for mult in (1, 2, 3):
        eta_val = mult / (4.0 * math.pi)
        tr = solve_exact_conformal_rta(
            tau0=0.01 * mult, tau_max=30.0 * mult, T0=1.20, xi0=200.0, eta_over_s=eta_val, n_grid=340, max_iter=250
        )
        # Asymptotic ideal Bjorken invariant: (eps * tau^(4/3))_inf, corrected for 1st-order NS tail:
        # eps(tau) * tau^(4/3) = C_inf * (1 - 2/(3 pi w_tilde) + ...) -> extrapolate C_inf using last point
        e_tau43 = (tr.T**4) * (tr.tau ** (4.0 / 3.0))
        # Exact 1st-order NS correction: eps*tau^(4/3) = C_inf * (1 - 8 eta/s / (3 tau T)) = C_inf * (1 - 2/(3 pi w_tilde))
        c_inf = float(e_tau43[-1] / (1.0 - 2.0 / (3.0 * math.pi * tr.w_tilde[-1])))
        E_gms = e_tau43 / c_inf
        gms_curves[f"eta_{mult}"] = {
            "eta_over_s_4pi": mult,
            "w_tilde": tr.w_tilde.tolist(),
            "E_gms": E_gms.tolist(),
            "E_at_w1": float(np.interp(1.0, tr.w_tilde, E_gms)),
            "E_at_w02": float(np.interp(0.2, tr.w_tilde, E_gms)),
        }
        print(
            f"  4pi*eta/s = {mult}: E_GMS(w~=0.2)={gms_curves[f'eta_{mult}']['E_at_w02']:.4f}, "
            f"E_GMS(w~=1.0)={gms_curves[f'eta_{mult}']['E_at_w1']:.4f}"
        )

    # Viscous entropy production S_inf / S_0 = (tau T^3)_inf / (tau_0 T_0^3) as a function of eta/s & xi0
    entropy_scan = []
    for mult in (1, 2, 3, 4):
        eta_val = mult / (4.0 * math.pi)
        for xi0 in (0.0, 10.0, 100.0):
            tr = solve_exact_conformal_rta(
                tau0=0.2, tau_max=60.0, T0=0.50, xi0=xi0, eta_over_s=eta_val, n_grid=260
            )
            e_tau43 = (tr.T**4) * (tr.tau ** (4.0 / 3.0))
            c_inf = float(e_tau43[-1] / (1.0 - 2.0 / (3.0 * math.pi * tr.w_tilde[-1])))
            s_ratio = float((c_inf**0.75) / (tr.tau[0] * (tr.T[0] ** 3)))
            entropy_scan.append(
                {
                    "eta_4pi": mult,
                    "xi0": xi0,
                    "w_tilde_0": float(tr.w_tilde[0]),
                    "S_inf_over_S0": s_ratio,
                    "delta_S_pct": 100.0 * (s_ratio - 1.0),
                }
            )
            if xi0 == 10.0:
                print(
                    f"  Entropy production (xi0=10, 4pi*eta/s={mult}, w~0={tr.w_tilde[0]:.3f}): "
                    f"S_inf/S_0 = {s_ratio:.3f} (+{100*(s_ratio-1):.1f}%)"
                )

    payload = {
        "exp1_attractor": {
            "rta_attractor": {
                "w_tilde": attr_rta.w_tilde.tolist(),
                "w": attr_rta.w.tolist(),
                "PL_over_PT": attr_rta.PL_over_PT.tolist(),
                "PL_over_eps": attr_rta.PL_over_eps.tolist(),
            },
            "dnmr_attractor": {
                "w_tilde": attr_dnmr.w_tilde.tolist(),
                "PL_over_PT": attr_dnmr.PL_over_PT.tolist(),
            },
            "ahydro_attractor": {
                "w_tilde": attr_ah.w_tilde.tolist(),
                "PL_over_PT": attr_ah.PL_over_PT.tolist(),
            },
            "rta_ensemble": rta_runs,
            "kinetic_2d_gammas": k2d_gammas,
            "summary": {
                "w_tilde_hyd": wt_hyd,
                "PL_over_PT_at_hyd": plpt_at_hyd,
                "w_tilde_iso_80": wt_iso80,
                "w_tilde_iso_90": wt_iso,
                "ratio_iso90_over_hyd": wt_iso / wt_hyd,
            },
        },
        "exp2_entropy_gms": {
            "gms_curves": gms_curves,
            "entropy_scan": entropy_scan,
        },
    }

    out_path = out_dir / "exp1_2_attractor_and_entropy.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Exp 1 & 2 to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

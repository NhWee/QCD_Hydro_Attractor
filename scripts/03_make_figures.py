"""Generate all 5 publication-quality Physical Review D figures for Study B (QCD_Hydro_Attractor)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import k1

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hydro_attractor.exact_rta import navier_stokes_PL_over_PT

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.{{pdf,png}}")


def make_fig1(d12: dict) -> None:
    """Fig 1: Universal Hydrodynamic Attractor, Memory Loss, and Theory Comparison."""
    e1 = d12["exp1_attractor"]
    summ = e1["summary"]
    wt_hyd = summ["w_tilde_hyd"]
    wt_iso = summ["w_tilde_iso_90"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    plt.subplots_adjust(wspace=0.25)

    # Panel (a): Memory loss of 6 extreme initial anisotropies onto exact RTA attractor
    ax = axes[0]
    colors = ["#1f77b4", "#17becf", "#2ca02c", "#ff7f0e", "#d62728", "#8c564b"]
    for (key, rec), col in zip(e1["rta_ensemble"].items(), colors):
        xi0 = rec["xi0"]
        ax.plot(rec["w_tilde"], rec["PL_over_PT"], color=col, lw=1.35, alpha=0.82, label=rf"$\xi_0 = {xi0:g}$")

    attr = e1["rta_attractor"]
    ax.plot(attr["w_tilde"], attr["PL_over_PT"], color="black", lw=2.3, ls="--", zorder=10, label="Exact RTA attractor")

    ax.axvline(wt_hyd, color="#d62728", ls=":", lw=1.3)
    ax.axvline(wt_iso, color="#2ca02c", ls=":", lw=1.3)
    ax.text(wt_hyd * 1.07, 0.14, rf"$\tilde{{w}}_{{\mathrm{{hyd}}}}={wt_hyd:.2f}$" + "\n" + rf"($P_L/P_T={summ['PL_over_PT_at_hyd']:.2f}$)",
            fontsize=8.0, color="#a81d1d", ha="left")
    ax.text(wt_iso * 0.93, 0.14, rf"$\tilde{{w}}_{{\mathrm{{iso,90}}}}={wt_iso:.2f}$" + "\n" + rf"(${summ['ratio_iso90_over_hyd']:.1f}\times$ later)",
            fontsize=8.0, color="#1b7a1b", ha="right")

    ax.set_xscale("log")
    ax.set_xlim(0.08, 12.0)
    ax.set_ylim(0.0, 1.45)
    ax.set_xlabel(r"$\tilde{w} = \tau T(\tau) / (4\pi \eta/s)$")
    ax.set_ylabel(r"$P_L / P_T$")
    ax.set_title(r"(a) Memory loss onto the universal RTA attractor")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=7.8)
    ax.grid(alpha=0.22, ls="--")

    # Panel (b): Exact RTA vs 2D QCD-like (gamma=0.5, 1.0) vs aHydro vs DNMR vs Navier-Stokes
    ax = axes[1]
    wt_ns = np.geomspace(0.32, 12.0, 200)
    w_ns = (4.0 * math.pi / 5.0) * wt_ns
    ax.plot(wt_ns, navier_stokes_PL_over_PT(w_ns), color="#7f7f7f", ls=":", lw=1.7, label="1st-order Navier–Stokes")
    ax.plot(e1["dnmr_attractor"]["w_tilde"], e1["dnmr_attractor"]["PL_over_PT"], color="#ff7f0e", ls="-.", lw=1.8, label="2nd-order DNMR")
    ax.plot(e1["ahydro_attractor"]["w_tilde"], e1["ahydro_attractor"]["PL_over_PT"], color="#1f77b4", ls="--", lw=1.9, label="Anisotropic hydro (aHydro)")
    ax.plot(attr["w_tilde"], attr["PL_over_PT"], color="black", lw=2.2, label=r"Exact RTA ($\gamma=0$)")

    k2g = e1["kinetic_2d_gammas"]
    ax.plot(k2g["gamma_0.5"]["w_tilde"], k2g["gamma_0.5"]["PL_over_PT"], color="#d62728", lw=2.0, ls="-", label=r"2D QCD-like EKT ($\gamma=0.5$)")
    ax.plot(k2g["gamma_1.0"]["w_tilde"], k2g["gamma_1.0"]["PL_over_PT"], color="#9467bd", lw=1.7, ls="-", alpha=0.9, label=r"2D Scalar-like ($\gamma=1.0$)")

    ax.axhline(1.0, color="#aaaaaa", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(0.08, 12.0)
    ax.set_ylim(-0.08, 1.08)
    ax.set_xlabel(r"$\tilde{w} = \tau T(\tau) / (4\pi \eta/s)$")
    ax.set_ylabel(r"$P_L / P_T$")
    ax.set_title(r"(b) Hydrodynamic approximations vs. $\gamma$-dependent kinetic theory")
    ax.legend(frameon=False, loc="lower right", fontsize=7.9)
    ax.grid(alpha=0.22, ls="--")

    _save(fig, "fig1_hydro_attractor_and_theories")


def make_fig2(d12: dict) -> None:
    """Fig 2: GMS Universal Energy/Entropy Attractor and Viscous Entropy Production."""
    e2 = d12["exp2_entropy_gms"]
    gms = e2["gms_curves"]
    escan = e2["entropy_scan"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    plt.subplots_adjust(wspace=0.26)

    # Panel (a): GMS energy attractor E(w_tilde) across 4pi*eta/s = 1, 2, 3
    ax = axes[0]
    styles = [
        ("eta_1", r"$4\pi\eta/s = 1$", "#1f77b4", "-", 2.4),
        ("eta_2", r"$4\pi\eta/s = 2$", "#d62728", "--", 2.0),
        ("eta_3", r"$4\pi\eta/s = 3$", "#2ca02c", ":", 2.0),
    ]
    for k, lbl, col, ls, lw in styles:
        ax.plot(gms[k]["w_tilde"], gms[k]["E_gms"], color=col, ls=ls, lw=lw, label=lbl)

    # Early-time w_tilde^(4/9) and late-time NS 1 - 2/(3 pi w_tilde) asymptotes
    wt_early = np.geomspace(0.02, 0.35, 60)
    c_early = gms["eta_2"]["E_at_w02"] / (0.2 ** (4.0 / 9.0))
    ax.plot(wt_early, c_early * (wt_early ** (4.0 / 9.0)), color="#555555", ls="-.", lw=1.3, label=r"Free-streaming $\propto \tilde{w}^{4/9}$")

    wt_late = np.geomspace(0.7, 15.0, 80)
    ax.plot(wt_late, 1.0 - 2.0 / (3.0 * math.pi * wt_late), color="black", ls=":", lw=1.3, label=r"NS $1 - 2/(3\pi\tilde{w})$")

    ax.axhline(1.0, color="#aaaaaa", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 15.0)
    ax.set_ylim(0.15, 1.08)
    ax.set_xlabel(r"$\tilde{w} = \tau T(\tau) / (4\pi \eta/s)$")
    ax.set_ylabel(r"$\mathcal{E}(\tilde{w}) = \varepsilon\tau^{4/3} / (\varepsilon\tau^{4/3})_\infty$")
    ax.set_title(r"(a) Universal GMS pre-equilibrium energy attractor")
    ax.legend(frameon=False, loc="lower right", fontsize=8.0)
    ax.grid(alpha=0.22, ls="--")

    # Panel (b): Pre-equilibrium viscous entropy production Delta S / S_0 vs 4pi*eta/s
    ax = axes[1]
    for xi0, lbl, col, mk in [
        (0.0, r"Isotropic ($\xi_0 = 0$)", "#1f77b4", "o-"),
        (10.0, r"Oblate CGC-like ($\xi_0 = 10$)", "#d62728", "s-"),
        (100.0, r"Extreme oblate ($\xi_0 = 100$)", "#2ca02c", "^-"),
    ]:
        pts = [r for r in escan if abs(r["xi0"] - xi0) < 1e-6]
        xs = [r["eta_4pi"] for r in pts]
        ys = [r["delta_S_pct"] for r in pts]
        ax.plot(xs, ys, mk, color=col, lw=1.9, ms=6.2, label=lbl)

    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlim(0.7, 4.3)
    ax.set_ylim(0.0, 115.0)
    ax.set_xlabel(r"$4\pi \eta/s$")
    ax.set_ylabel(r"Viscous entropy production $\Delta S / S_0\;[\%]$")
    ax.set_title(r"(b) Entropy generation ($\tau_0=0.2\;\mathrm{fm}/c$, $T_0=0.5\;\mathrm{GeV}$)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.2)
    ax.grid(alpha=0.22, ls="--")

    _save(fig, "fig2_gms_entropy_scaling")


def make_fig3(d34: dict) -> None:
    """Fig 3: Operational Thermometry (Landau vs Slope vs Dilepton) & Emergent Tsallis q(w_tilde)."""
    th0 = d34["exp3_thermometry"]["conformal_gamma0"]
    th5 = d34["exp3_thermometry"]["qcd_gamma05"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    plt.subplots_adjust(wspace=0.26)

    # Panel (a): T_op / T_Landau vs w_tilde
    ax = axes[0]
    ax.axhline(1.0, color="black", lw=1.0, ls=":", label=r"Exact Landau $T_{\mathrm{Landau}}$")

    wt5 = np.array(th5["w_tilde"])
    tL5 = np.array(th5["T_landau"])
    ax.plot(wt5, np.array(th5["T_slope"]) / tL5, "o-", color="#d62728", lw=2.0, ms=4.5, label=r"$T_{\mathrm{slope}}/T_L$ (QCD $\gamma=0.5$)")
    ax.plot(wt5, np.array(th5["T_dilepton_inst"]) / tL5, "s-", color="#1f77b4", lw=2.0, ms=4.5, label=r"$T_{\mathrm{dilepton}}^{\mathrm{inst}}/T_L$ (QCD $\gamma=0.5$)")
    ax.plot(wt5, np.array(th5["T_tsallis"]) / tL5, "^-", color="#2ca02c", lw=1.7, ms=4.2, label=r"Tsallis $T_q/T_L$ (QCD $\gamma=0.5$)")

    wt0 = np.array(th0["w_tilde"])
    tL0 = np.array(th0["T_landau"])
    ax.plot(wt0, np.array(th0["T_slope"]) / tL0, "--", color="#d62728", lw=1.4, alpha=0.7, label=r"$T_{\mathrm{slope}}/T_L$ (RTA $\gamma=0$)")
    ax.plot(wt0, np.array(th0["T_dilepton_inst"]) / tL0, "--", color="#1f77b4", lw=1.4, alpha=0.7, label=r"$T_{\mathrm{dilepton}}^{\mathrm{inst}}/T_L$ (RTA $\gamma=0$)")

    ax.axvline(0.84, color="#666666", ls=":", lw=1.1)
    ax.text(0.89, 1.50, r"$\tilde{w}_{\mathrm{hyd}}$", fontsize=8.5, color="#444444")
    ax.set_xscale("log")
    ax.set_xlim(0.16, 5.5)
    ax.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0])
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.get_xaxis().set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(0.55, 1.62)
    ax.set_xlabel(r"$\tilde{w} = \tau T_{\mathrm{Landau}} / (4\pi \eta/s)$")
    ax.set_ylabel(r"Operational temperature ratio $T_{\mathrm{op}} / T_{\mathrm{Landau}}$")
    ax.set_title(r"(a) Anisotropy bias: hadronic $p_T$ slope vs. dilepton $M_{\ell\ell}$")
    ax.legend(frameon=False, loc="upper right", fontsize=7.5)
    ax.grid(alpha=0.22, ls="--")

    # Panel (b): First-principles emergence & relaxation of Tsallis q(w_tilde)
    ax = axes[1]
    ax.axhline(1.0, color="black", lw=1.0, ls=":", label="Boltzmann equilibrium ($q=1$)")
    ax.axhspan(1.08, 1.15, color="#fff0d9", alpha=0.65, label=r"Phenomenological LHC/RHIC $q$ band")

    ax.plot(wt5, th5["q_tsallis"], "s-", color="#d62728", lw=2.1, ms=5.0, label=r"QCD-like EKT ($\gamma=0.5$, $\tau_R\propto \sqrt{p}$)")
    ax.plot(wt0, th0["q_tsallis"], "o--", color="#1f77b4", lw=1.8, ms=4.5, label=r"Conformal RTA ($\gamma=0$, $\tau_R=\mathrm{const}$)")

    ax.axvline(0.84, color="#666666", ls=":", lw=1.1)
    ax.text(0.89, 1.006, r"$\tilde{w}_{\mathrm{hyd}}$", fontsize=8.5, color="#444444")
    ax.set_xscale("log")
    ax.set_xlim(0.16, 5.5)
    ax.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0])
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.get_xaxis().set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(0.99, 1.175)
    ax.set_xlabel(r"$\tilde{w} = \tau T_{\mathrm{Landau}} / (4\pi \eta/s)$")
    ax.set_ylabel(r"Emergent Tsallis parameter $q(\tilde{w})$")
    ax.set_title(r"(b) Dynamical emergence of Tsallis $q(\tilde{w}) > 1$ from kinetic theory")
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)
    ax.grid(alpha=0.22, ls="--")

    _save(fig, "fig3_operational_thermometry")


def make_fig4(d34: dict) -> None:
    """Fig 4: Microscopic Non-Thermal p_T Spectra & Time-Integrated IMR Dilepton Thermometry."""
    th5 = d34["exp3_thermometry"]["qcd_gamma05"]
    sp = th5["example_spectra"]
    dil = th5["dilepton_integrated"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): Ratio of microscopic mid-rapidity spectrum to equilibrium vs dimensionless p_T / T_Landau
    ax = axes[0]
    pT = np.array(sp["pT"])

    for tag, spec_k, tL_k, w_k, q_k, col, ls in [
        ("Pre-eq", "early_spec", "early_T_landau", "early_w_tilde", "early_q", "#d62728", "-"),
        ("Hydro", "late_spec", "late_T_landau", "late_w_tilde", "late_q", "#1f77b4", "--"),
    ]:
        tL = sp[tL_k]
        x_dim = pT / tL
        mask = (x_dim >= 1.0) & (x_dim <= 11.0)
        xm = x_dim[mask]
        pT_m = pT[mask]
        spec_arr = np.array(sp[spec_k])[mask]
        eq_shape = pT_m * k1(xm)
        # Normalize both at p_T / T_Landau ~= 2.5
        i_norm = int(np.argmin(np.abs(xm - 2.5)))
        ratio = (spec_arr / spec_arr[i_norm]) / (eq_shape / eq_shape[i_norm])
        ax.plot(xm, ratio, ls=ls, color=col, lw=2.1,
                label=rf"{tag} ($\tilde{{w}}={sp[w_k]:.2f}$, $q={sp[q_k]:.3f}$)")

    ax.axhline(1.0, color="black", lw=1.0, ls=":", label=r"Thermal $p_T K_1(p_T/T_{\mathrm{Landau}})$")
    ax.set_yscale("log")
    ax.set_xlim(1.0, 11.0)
    ax.set_ylim(0.55, 45.0)
    ax.set_xlabel(r"$p_T / T_{\mathrm{Landau}}$")
    ax.set_ylabel(r"Normalized $(dN/d^2p_T dy) / (dN/d^2p_T dy)_{\mathrm{eq}}$")
    ax.set_title(r"(a) Non-thermal high-$p_T$ tail in QCD-like ($\gamma=0.5$) kinetic theory")
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)
    ax.grid(alpha=0.22, ls="--")

    # Panel (b): Time-integrated IMR dilepton spectrum (Pre-eq vs Hydro vs Total)
    ax = axes[1]
    M = np.array(dil["M_imr"])
    y_tot = np.array(dil["yield_total"])
    y_pre = np.array(dil["yield_preeq"])
    y_hyd = np.array(dil["yield_hydro"])

    ax.semilogy(M, y_tot, "o-", color="black", lw=2.1, ms=4.5,
                label=rf"Total ($T_{{\mathrm{{EM}}}} = {1e3*dil['T_em_total_GeV']:.0f}\;\mathrm{{MeV}}$)")
    ax.semilogy(M, y_pre, "s--", color="#d62728", lw=1.8, ms=4.2,
                label=rf"Pre-eq $\tilde{{w}}<1$ ($T_{{\mathrm{{EM}}}} = {1e3*dil['T_em_preeq_GeV']:.0f}\;\mathrm{{MeV}}$)")
    ax.semilogy(M, y_hyd, "^-.", color="#1f77b4", lw=1.8, ms=4.2,
                label=rf"Hydro $\tilde{{w}}\geq 1$ ($T_{{\mathrm{{EM}}}} = {1e3*dil['T_em_hydro_GeV']:.0f}\;\mathrm{{MeV}}$)")

    ax.text(1.04, float(y_hyd[-1]) * 1.35,
            rf"Pre-eq share at $M=2\;\mathrm{{GeV}}$: ${100*dil['preeq_fraction_at_2GeV']:.1f}\%$" + "\n"
            + r"STAR 2024 IMR: $338\pm 59\;\mathrm{MeV}$",
            fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#cccccc", lw=0.8))

    ax.set_xlim(0.95, 2.85)
    ax.set_xlabel(r"Dilepton invariant mass $M_{\ell\ell}\;[\mathrm{GeV}]$")
    ax.set_ylabel(r"$dN_{\ell\ell} / (d^2x_\perp\, d\eta_s\, dM)\;[\mathrm{GeV}^3\,\mathrm{fm}^2]$")
    ax.set_title(r"(b) Time-integrated IMR dilepton thermometry ($\tau_0 \to T_{\mathrm{fo}}=155\;\mathrm{MeV}$)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.9)
    ax.grid(alpha=0.22, ls="--")

    _save(fig, "fig4_dilepton_imr_thermometry")


def make_fig5(d12: dict, d34: dict) -> None:
    """Fig 5: Small Systems (pp, p-Pb) vs Large Systems (Pb-Pb) on the Universal Attractor."""
    attr = d12["exp1_attractor"]["rta_attractor"]
    sys_d = d34["exp4_systems"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): Collision systems mapped onto the attractor P_L/P_T(w_tilde)
    ax = axes[0]
    ax.plot(attr["w_tilde"], attr["PL_over_PT"], color="#bbbbbb", lw=2.8, label="Universal RTA attractor")
    ax.axvspan(0.1, 0.84, color="#ffe8e6", alpha=0.45, label=r"Pre-hydrodynamization ($\tilde{w}<\tilde{w}_{\mathrm{hyd}}$)")
    ax.axvspan(0.84, 3.0, color="#fff7e0", alpha=0.45, label=r"Viscous hydro / anisotropic")
    ax.axvspan(3.0, 10.0, color="#e6f5ea", alpha=0.45, label=r"Near-equilibrium QGP")

    sys_styles = [
        ("pp_HM", r"High-mult. $pp$", "#9467bd"),
        ("pPb_cent", r"Central $p$–Pb", "#ff7f0e"),
        ("PbPb_periph", r"Periph. Pb–Pb", "#1f77b4"),
        ("PbPb_cent", r"Central Pb–Pb", "#d62728"),
    ]
    for key, lbl, col in sys_styles:
        rec = sys_d[key]
        wt_06 = rec["at_tau06"]["w_tilde"]
        pl_06 = rec["at_tau06"]["PL_over_PT"]
        wt_end = rec["w_tilde_at_tau_eff"]
        pl_end = rec["PL_over_PT_at_tau_eff"]
        wt_arr = np.array(rec["w_tilde"])
        pl_arr = np.array(rec["PL_over_PT"])
        tau_arr = np.array(rec["tau"])
        m_seg = (tau_arr >= 0.6) & (tau_arr <= rec["tau_eff_3D_fm"])
        ax.plot(wt_arr[m_seg], pl_arr[m_seg], color=col, lw=2.6, zorder=8)
        ax.plot(wt_06, pl_06, "o", color=col, ms=6.5, mfc="white", mew=1.6, zorder=9)
        ax.plot(wt_end, pl_end, "*", color=col, ms=10.5, zorder=10, label=rf"{lbl} ($\tau_{{\mathrm{{eff}}}}={rec['tau_eff_3D_fm']:.1f}\;\mathrm{{fm}}/c$)")

    ax.set_xscale("log")
    ax.set_xlim(0.20, 6.0)
    ax.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0])
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.get_xaxis().set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(0.15, 0.96)
    ax.set_xlabel(r"$\tilde{w} = \tau T(\tau) / (4\pi \eta/s)$ ($\eta/s = 2/4\pi$)")
    ax.set_ylabel(r"$P_L / P_T$")
    ax.set_title(r"(a) System trajectories: $\circ$ ($\tau_0=0.6$) $\to$ $\star$ ($\tau_{\mathrm{eff}} = \min(\tau_{\mathrm{fo}}, R_\perp)$)")
    ax.legend(frameon=False, loc="lower right", fontsize=7.4)
    ax.grid(alpha=0.22, ls="--")

    # Panel (b): Bar comparison of final w_tilde and P_L/P_T across systems
    ax = axes[1]
    labels = [r"HM $pp$", r"Central $p$–Pb", r"Periph. Pb–Pb", r"Central Pb–Pb"]
    keys = ["pp_HM", "pPb_cent", "PbPb_periph", "PbPb_cent"]
    x = np.arange(len(keys))
    w_end = [sys_d[k]["w_tilde_at_tau_eff"] for k in keys]
    pl_end = [sys_d[k]["PL_over_PT_at_tau_eff"] for k in keys]

    width = 0.36
    b1 = ax.bar(x - width / 2, w_end, width, color="#1f77b4", alpha=0.88, label=r"Final $\tilde{w}(\tau_{\mathrm{eff}})$ (left axis)")
    ax.axhline(0.84, color="#1f77b4", ls="--", lw=1.1, alpha=0.75)
    ax.text(-0.46, 0.93, r"$\tilde{w}_{\mathrm{hyd}} = 0.84$", fontsize=8.0, color="#1f77b4", ha="left")
    ax.set_ylabel(r"Final $\tilde{w}(\tau_{\mathrm{eff}})$", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.set_ylim(0.0, 3.7)

    ax2 = ax.twinx()
    b2 = ax2.bar(x + width / 2, pl_end, width, color="#d62728", alpha=0.82, label=r"Final $P_L/P_T(\tau_{\mathrm{eff}})$ (right axis)")
    ax2.set_ylabel(r"Final $P_L / P_T(\tau_{\mathrm{eff}})$", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(0.0, 1.05)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_title(r"(b) Why Pb–Pb equilibrates while $pp$/$p$–Pb stay pre-equilibrium")
    handles = [b1, b2]
    ax.legend(handles, [h.get_label() for h in handles], frameon=False, loc="upper left", fontsize=8.0)
    ax.grid(axis="y", alpha=0.22, ls="--")

    _save(fig, "fig5_small_vs_large_systems")


def make_fig6(d5: dict) -> None:
    """Fig 6: Universal Tsallis q(w_tilde) Attractor Collapse & Quark Chemical Equilibration Audit."""
    u = d5["audit1_universality"]
    ch = d5["audit2_chemical_equilibration"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): Universal Tsallis q(w_tilde) collapse across eta/s in {1,2,3} and xi0 in {0,10,100}
    ax = axes[0]
    ax.axhline(1.0, color="black", lw=0.9, ls=":")
    ax.axvline(0.84, color="#666666", ls=":", lw=1.1)
    ax.text(0.89, 1.006, r"$\tilde{w}_{\mathrm{hyd}}$", fontsize=8.5, color="#444444")

    curves = [
        ("eta1_xi10", r"$4\pi\eta/s=1,\;\xi_0=10$", "#1f77b4", "-", "o"),
        ("eta2_xi10", r"$4\pi\eta/s=2,\;\xi_0=10$ (base)", "#d62728", "-", "s"),
        ("eta3_xi10", r"$4\pi\eta/s=3,\;\xi_0=10$", "#2ca02c", "--", "^"),
        ("eta2_xi0", r"$4\pi\eta/s=2,\;\xi_0=0$ (iso.)", "#9467bd", "-.", "D"),
        ("eta2_xi100", r"$4\pi\eta/s=2,\;\xi_0=100$ (oblate)", "#ff7f0e", ":", "v"),
    ]
    for key, lbl, col, ls, mk in curves:
        rec = u[key]
        ax.plot(rec["w_tilde"], rec["q_tsallis"], ls=ls, marker=mk, ms=4.2, color=col, lw=1.8, alpha=0.9, label=lbl)

    ax.set_xscale("log")
    ax.set_xlim(0.16, 5.5)
    ax.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0])
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.get_xaxis().set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(0.995, 1.16)
    ax.set_xlabel(r"$\tilde{w} = \tau T_{\mathrm{Landau}} / (4\pi\eta/s)$")
    ax.set_ylabel(r"Emergent Tsallis $q(\tilde{w})$ (QCD $\gamma=0.5$)")
    ax.set_title(r"(a) Universal collapse of microscopic $q(\tilde{w})$ onto an attractor")
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)
    ax.grid(alpha=0.22, ls="--")

    # Panel (b): Quark chemical equilibration w_chem vs IMR T_EM and pre-eq yield fraction
    ax = axes[1]
    wcs = [0.0, 0.5, 1.0, 1.5]
    tems = [ch[f"wchem_{w:.1f}"]["T_em_total_MeV"] for w in wcs]
    fracs = [100.0 * ch[f"wchem_{w:.1f}"]["preeq_fraction_at_2GeV"] for w in wcs]

    ax.axhspan(338.0 - 59.0, 338.0 + 59.0, color="#ffe8cc", alpha=0.55, label=r"STAR 2024 IMR ($338\pm 59\;\mathrm{MeV}$)")
    ax.axhline(338.0, color="#cc6600", ls=":", lw=1.1)
    l1, = ax.plot(wcs, tems, "o-", color="#d62728", lw=2.1, ms=6.2, label=r"Time-integrated $T_{\mathrm{EM}}^{\mathrm{tot}}$ (left axis)")
    ax.set_xlabel(r"Quark chemical equilibration scale $\tilde{w}_{\mathrm{chem}}$")
    ax.set_ylabel(r"IMR dilepton temperature $T_{\mathrm{EM}}^{\mathrm{tot}}\;[\mathrm{MeV}]$", color="#d62728")
    ax.tick_params(axis="y", labelcolor="#d62728")
    ax.set_xticks(wcs)
    ax.set_xlim(-0.12, 1.62)
    ax.set_ylim(210.0, 415.0)
    ax.grid(alpha=0.22, ls="--")

    ax2 = ax.twinx()
    l2, = ax2.plot(wcs, fracs, "s--", color="#1f77b4", lw=1.9, ms=6.0, label=r"Pre-eq share at $M=2\;\mathrm{GeV}$ (right axis)")
    ax2.set_ylabel(r"Pre-equilibrium ($\tilde{w}<1$) share at $2\;\mathrm{GeV}\;[\%]$", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.set_ylim(0.0, 72.0)

    # Combine legends cleanly
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, frameon=False, loc="upper right", fontsize=7.6)
    ax.set_title(r"(b) IMR dileptons as a clock for quark chemical equilibration")

    _save(fig, "fig6_audit_universality_and_chemistry")


def main():
    d12 = json.loads((ROOT / "results" / "exp1_2_attractor_and_entropy.json").read_text())
    d34 = json.loads((ROOT / "results" / "exp3_4_thermometry_and_systems.json").read_text())
    d5 = json.loads((ROOT / "results" / "exp5_verification_audit.json").read_text())
    make_fig1(d12)
    make_fig2(d12)
    make_fig3(d34)
    make_fig4(d34)
    make_fig5(d12, d34)
    make_fig6(d5)


if __name__ == "__main__":
    main()


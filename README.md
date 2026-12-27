# QCD_Hydro_Attractor: Pre-Equilibrium Hydrodynamic Attractors & Operational Thermometry in Relativistic Kinetic Theory

> **Paper 3 (Study B)** in the theoretical QCD research series alongside [`NhWee/Th_agy`](https://github.com/NhWee/Th_agy) (Small-$x$ Gluon TMDs & EIC Dijets) and [`NhWee/TMD_CS_Kernel`](https://github.com/NhWee/TMD_CS_Kernel) (Nonperturbative Collins–Soper Kernel).

This repository implements an analytically verified, energy-conserving 0+1D Bjorken relativistic kinetic theory & hydrodynamics framework — combining the exact conformal RTA Volterra solver, 2nd-order DNMR and anisotropic hydrodynamics (aHydro), a full 2D comoving-momentum Boltzmann solver with QCD-like momentum-dependent relaxation ($\tau_R(p,\tau) \propto (p/T_*)^\gamma$), quark chemical equilibration ($q_{\mathrm{chem}}(\tilde{w})$), and singularity-free Legendre-decomposed Born $q\bar{q}\to\ell^+\ell^-$ dilepton emission (cross-checked against direct 4D Monte Carlo at $\xi=10$ and Fermi–Dirac statistics) — together with 6 publication figures, Korean Notion notes, and a REVTeX 4-2 *Physical Review D* manuscript ([`paper/main.pdf`](paper/main.pdf)).

## Key Results
- **Hydrodynamization vs. Isotropization (`7.41×` timescale separation):** Extreme initial anisotropies ($\xi_0\in[-0.9, 100]$) collapse onto the universal conformal RTA attractor at **$\tilde{w}_{\mathrm{hyd}} = 0.841$** ($P_L/P_T = 0.458$), whereas $90\%$ isotropization occurs at **$\tilde{w}_{\mathrm{iso},90} = 6.236$** (**7.41× later**).
- **Exact GMS Energy/Entropy Attractor:** Across $4\pi\eta/s \in \{1, 2, 3\}$, $\mathcal{E}(\tilde{w}) = \varepsilon\tau^{4/3}/(\varepsilon\tau^{4/3})_\infty$ collapses to 4 significant digits (`0.5142` at $\tilde{w}=0.2$, `0.8143` at $\tilde{w}=1.0$), with viscous entropy production $\Delta S/S_0 = +31\%\text{--}87\%$ for CGC-like $\xi_0=10$.
- **Operational Thermometry & Microscopic Tsallis Attractor:**
  - At early pre-equilibrium ($\tilde{w}=0.34$), mid-rapidity hadronic $T_{\mathrm{slope}}$ overestimates $T_{\mathrm{Landau}}$ by **+50.5%**, whereas Lorentz-invariant dilepton $T_{\mathrm{EM}}^{\mathrm{inst}}$ tracks $T_{\mathrm{Landau}}$ within **+3.9%**.
  - QCD-like momentum-dependent relaxation ($\gamma=0.5$, $\tau_R\propto\sqrt{p}$) dynamically generates **Tsallis $q(\tilde{w}) \approx 1.10\text{--}1.13$** that **themselves collapse onto a universal microscopic Tsallis attractor** for $\tilde{w}\gtrsim\tilde{w}_{\mathrm{hyd}}$ ($q(\tilde{w}=2) = 1.031 \pm 0.003$ across $4\pi\eta/s\in\{1,2,3\}$ and $\xi_0\in[0,100]$).
- **Quark Chemical Equilibration Clock & Quantum Statistics Audit:**
  - Incorporating Kurkela–Mazeliauskas / Coquet et al. quark suppression ($q_{\mathrm{chem}}(\tilde{w}) = 1 - e^{-(\tilde{w}/\tilde{w}_{\mathrm{chem}})^{1.5}}$) shifts time-integrated IMR dilepton $T_{\mathrm{EM}}^{\mathrm{tot}}$ from **$325.6\;\mathrm{MeV}$** ($\tilde{w}_{\mathrm{chem}}=0$, 54.2% pre-eq share) to **$290.0\;\mathrm{MeV}$** ($\tilde{w}_{\mathrm{chem}}=0.5$, 33.8%) and **$263.1\;\mathrm{MeV}$** ($\tilde{w}_{\mathrm{chem}}=1.0$, 17.0%), turning IMR dileptons into a direct clock against STAR 2024 ($338\pm 59\;\mathrm{MeV}$). Fermi–Dirac Pauli blocking hardens $T_{\mathrm{EM}}$ by $+2.5\text{--}8.1\%$.
- **Small Systems ($pp$, $p$–Pb) vs. Large Systems (Pb–Pb):** Central Pb–Pb reaches $\tilde{w} = 3.14$ ($P_L/P_T = 0.81$), while high-multiplicity $pp$ ($\tilde{w}=0.70$, $P_L/P_T=0.40$) and central $p$–Pb ($\tilde{w}=0.95$, $P_L/P_T=0.49$) undergo 3D rarefaction directly on the pre-equilibrium attractor.

## Reproducing All Results
```bash
.venv/bin/pytest -v                               # 10/10 analytical, MC & convergence tests
.venv/bin/python scripts/01_run_attractor_and_entropy.py
.venv/bin/python scripts/02_run_thermometry_and_systems.py
.venv/bin/python scripts/04_run_verification_audit.py
.venv/bin/python scripts/03_make_figures.py
```

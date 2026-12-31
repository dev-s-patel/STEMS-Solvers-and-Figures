import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
# STEMS v2 — PILLAR 3: COLORED SU(7)/SO(7) pNGB DYNAMICS,
# phi_LQ PROTON-DECAY (p -> K+ nu) AUDIT, AND pi_3(SU(7)/SO(7)) = Z_2 DEFECT
# Locked SCALE M8+ inputs:
#   4 psi_4 + 6 chi_{q,5} + 1 chi_{l,5}, f_H in [1.00, 1.25] TeV (edge 0.85 TeV)
#   m_rho = 4 f_H, MAC ratio Lambda_chi / Lambda_psi = 1.59, alpha_s = 0.085
#   Lambda_conf = 10 TeV, E_cell = 5.9867e18 GeV
# ==============================================================================
ALPHA_S = 0.085
V_EW = 246.22             # GeV
G_STAR = 4.0              # m_rho / f_H
E_S = 5.45
E_CELL = 5.9867e18        # GeV
LAMBDA_CONF = 1.0e4       # GeV
MAC_RATIO = 1.59          # Lambda_chi / Lambda_psi after chi decoupling

# Casimirs for SU(3)_c representations
C2_8 = 3.0
C2_6 = 10.0 / 3.0
C2_3 = 4.0 / 3.0

# Super-Kamiokande bound: tau(p -> K+ nu) > 5.9e33 yr
HBAR_GEVS = 6.582119569e-25
SEC_PER_YR = 3.15576e7
TAU_SK_YR = 5.9e33
GAMMA_SK_GEV = HBAR_GEVS / (TAU_SK_YR * SEC_PER_YR)
M_P = 0.938272            # GeV
M_K = 0.493677            # GeV
F_PI = 0.1304             # GeV
W0_K = 0.13               # GeV^2 (lattice proton-decay matrix element for p -> K+ nu)

# Light fermion MS-bar masses at ~1 TeV (GeV) for partial-compositeness mixing estimates
M_U = 1.1e-3
M_D = 2.4e-3
M_S = 0.048
M_NU = 0.05e-9            # 0.05 eV


def m_qcd_loop(C2_R, m_rho_chi):
    return math.sqrt(3.0 * C2_R * ALPHA_S * math.log(2.0) / (2.0 * math.pi)) * m_rho_chi


def gmor_spectrum(f_H, m_chi_q, m_chi_l, mac_boost=1.0):
    """Compute SU(7)/SO(7) pNGB masses (TeV) with NDA condensate B_chi = m_rho_chi.
       m_chi_q, m_chi_l in GeV; f_H in GeV."""
    m_rho_chi = 4.0 * f_H * mac_boost
    B_chi = m_rho_chi  # Standard NDA: <chi chi> / f_chi^2 ~ m_rho_chi
    m8_sq = m_qcd_loop(C2_8, m_rho_chi)**2 + 2.0 * B_chi * m_chi_q
    m6_sq = m_qcd_loop(C2_6, m_rho_chi)**2 + 2.0 * B_chi * m_chi_q
    mlq_sq = m_qcd_loop(C2_3, m_rho_chi)**2 + B_chi * (m_chi_q + m_chi_l)
    ms0_sq = 2.0 * B_chi * (m_chi_q + 6.0 * m_chi_l) / 7.0
    return (
        math.sqrt(m8_sq) / 1e3,
        math.sqrt(m6_sq) / 1e3,
        math.sqrt(mlq_sq) / 1e3,
        math.sqrt(ms0_sq) / 1e3,
    )


def proton_lifetime_yr(lam_eff, m_lq_GeV):
    """Compute tau(p -> K+ nu) in years from C_eff = lam_eff / m_lq^2."""
    if lam_eff <= 0.0:
        return float("inf")
    C_eff = lam_eff / (m_lq_GeV ** 2)
    phase_space = (M_P / (32.0 * math.pi)) * ((1.0 - (M_K / M_P) ** 2) ** 2)
    gamma = phase_space * ((C_eff * W0_K / F_PI) ** 2)
    return HBAR_GEVS / (gamma * SEC_PER_YR)


def main():
    print("=== 1. SU(7)/SO(7) COLORED pNGB & LEPTOQUARK SPECTRUM (GMOR + QCD LOOP) ===")
    print("  (a) Pure QCD-loop floors (m_chi_q = m_chi_l = 0, conservative m_rho_chi = 4 f_H):")
    for f_H in (850.0, 1000.0, 1250.0):
        m8, m6, mlq, ms0 = gmor_spectrum(f_H, 0.0, 0.0, mac_boost=1.0)
        print(f"    f_H={f_H:4.0f} GeV | pi_8={m8:.3f} TeV | pi_6={m6:.3f} TeV | phi_LQ={mlq:.3f} TeV | s_0={ms0:.3f} TeV")

    print("\n  (b) Pure QCD-loop with MAC ordering (m_rho_chi = 1.59 * 4 f_H):")
    for f_H in (850.0, 1000.0, 1250.0):
        m8, m6, mlq, ms0 = gmor_spectrum(f_H, 0.0, 0.0, mac_boost=MAC_RATIO)
        print(f"    f_H={f_H:4.0f} GeV | pi_8={m8:.3f} TeV | pi_6={m6:.3f} TeV | phi_LQ={mlq:.3f} TeV | s_0={ms0:.3f} TeV")

    # Solve minimum bare masses (m_chi_q, m_chi_l) at conservative m_rho_chi = 4 TeV (f_H = 1 TeV)
    # to clear LHC Run-2 bounds: m_pi8 >= 1.50 TeV, m_pi6 >= 1.55 TeV, m_LQ >= 1.80 TeV
    m_rho_nom = 4000.0
    m_chi_q_min = max(0.0, (1500.0**2 - m_qcd_loop(C2_8, m_rho_nom)**2) / (2.0 * m_rho_nom))
    m_chi_l_min = max(0.0, (1800.0**2 - m_qcd_loop(C2_3, m_rho_nom)**2) / m_rho_nom - m_chi_q_min)
    print("\n  (c) Minimum bare hyperfermion masses at conservative f_H = 1.00 TeV (m_rho_chi = 4 TeV)")
    print("      to clear m_pi8 >= 1.50 TeV and m_phi_LQ >= 1.80 TeV:")
    print(f"    m_chi_q >= {m_chi_q_min:.1f} GeV,  m_chi_l >= {m_chi_l_min:.1f} GeV")
    m8_b, m6_b, mlq_b, ms0_b = gmor_spectrum(1000.0, 150.0, 550.0, mac_boost=1.0)
    print(f"    Benchmark (m_chi_q = 150 GeV, m_chi_l = 550 GeV): "
          f"pi_8={m8_b:.3f} TeV, pi_6={m6_b:.3f} TeV, phi_LQ={mlq_b:.3f} TeV, s_0={ms0_b:.3f} TeV")

    # ==========================================================================
    # 2. PROTON DECAY (p -> K+ nu) AUDIT VIA phi_LQ
    # ==========================================================================
    print("\n=== 2. phi_LQ PROTON-DECAY (p -> K+ nu) AUDIT ===")
    # Required effective coupling bound at m_LQ = 1.85 TeV
    m_lq_ref = mlq_b * 1e3  # GeV
    ps = (M_P / (32.0 * math.pi)) * ((1.0 - (M_K / M_P) ** 2) ** 2)
    C_max = math.sqrt(GAMMA_SK_GEV / ps) * (F_PI / W0_K)
    lam_max_sk = C_max * (m_lq_ref ** 2)
    print(f"  Super-K bound (tau > 5.9e33 yr) at m_LQ = {m_lq_ref/1e3:.2f} TeV: "
          f"|lam_LQ * lam_QQ| < {lam_max_sk:.2e} (Lambda_eff > {1.0/math.sqrt(C_max):.2e} GeV)")

    # Symmetric partial-compositeness mixing factors eps_f = sqrt(m_f / (g_* v / sqrt(2)))
    v_eff = G_STAR * V_EW / math.sqrt(2.0)
    eps_u = math.sqrt(M_U / v_eff)
    eps_d = math.sqrt(M_D / v_eff)
    eps_s = math.sqrt(M_S / v_eff)
    eps_nu_dirac = math.sqrt(M_NU / v_eff)
    lam_pc_unprotected = (G_STAR ** 2) * eps_u * eps_d * eps_s * eps_nu_dirac
    tau_unprotected = proton_lifetime_yr(lam_pc_unprotected, m_lq_ref)

    # With heavy Majorana nu^c at M_nuR = 56.5 TeV (CHORD dim-6 seesaw) and 1.02e10 GeV (Type-I)
    th_56 = math.sqrt(M_NU / 56.5e3)
    th_10 = math.sqrt(M_NU / 1.02e10)
    # In Majorana case, eps_nuR ~ O(1) or eps_0 = 0.0212, suppressed by active-sterile mixing th_nu
    lam_pc_maj56 = (G_STAR ** 2) * eps_u * eps_d * eps_s * 0.0212 * th_56
    lam_pc_maj10 = (G_STAR ** 2) * eps_u * eps_d * eps_s * 0.0212 * th_10

    # With microscopic U(1)_B conservation in Sp(4) Model M8+:
    #   chi_q carries B = +1/3, chi_l carries B = 0 => phi_LQ = (chi_q chi_l) carries B = +1/3!
    #   => phi_LQ (u^c nu^c) conserves B (Delta B = 0), while phi_LQ^* (d^c s^c) has Delta B = -1 (FORBIDDEN!)
    #   Only Planck-suppressed Delta B = 1 spurions (Lambda_conf / E_cell ~ 1.67e-15) can induce lam_QQ:
    lam_planck_B = (G_STAR * eps_u * eps_nu_dirac) * (G_STAR * eps_d * eps_s * (LAMBDA_CONF / E_CELL))
    tau_planck_B = proton_lifetime_yr(lam_planck_B, m_lq_ref)

    print(f"  (i)  Unprotected light Dirac nu^c (PC only) : |lam_eff| = {lam_pc_unprotected:.2e} => tau = {tau_unprotected:.2e} yr [RULED OUT]")
    print(f"  (ii) Unprotected Majorana (M_R=56.5 TeV)    : |lam_eff| = {lam_pc_maj56:.2e} => tau = {proton_lifetime_yr(lam_pc_maj56, m_lq_ref):.2e} yr [RULED OUT]")
    print(f"  (iii)Unprotected Majorana (M_R=1.02e10 GeV) : |lam_eff| = {lam_pc_maj10:.2e} => tau = {proton_lifetime_yr(lam_pc_maj10, m_lq_ref):.2e} yr [RULED OUT]")
    print(f"  (iv) Microscopic U(1)_B in Sp(4) M8+        : lam_QQ = 0 at renormalizable level;")
    print(f"       Planck-suppressed Delta B=1 (10TeV/E_cell): |lam_eff| = {lam_planck_B:.2e} => tau = {tau_planck_B:.2e} yr [SAFE!]")

    # ==========================================================================
    # 3. pi_3(SU(7)/SO(7)) = Z_2 COLORED DEFECT MASS & COSMOLOGICAL SAFETY
    # ==========================================================================
    print("\n=== 3. pi_3(SU(7)/SO(7)) = Z_2 TOPOLOGICAL DEFECT & COSMOLOGY ===")
    # Embedded SO(3) = S^3/Z_2 Skyrmion mass scale M_def ~ 13.38 * f_chi
    for f_H in (850.0, 1000.0, 1250.0):
        M_def_lo = 13.380 * f_H / 1e3
        M_def_hi = 13.380 * (MAC_RATIO * f_H) / 1e3
        T_rh_max = (M_def_lo * 1e3) / 30.0  # Boltzmann suppression e^{-30} ~ 1e-13
        print(f"  f_H={f_H:4.0f} GeV | M_def(Z_2) in [{M_def_lo:.2f}, {M_def_hi:.2f}] TeV | "
              f"Safe T_RH (if stable) < {T_rh_max:.0f} GeV")

    # Microscopic unwinding / Sp(4) core dissolution rate:
    # Above Lambda_conf = 10 TeV, the Z_2 defect has N_chi = 0 (mod 2) and is NOT protected by any
    # microscopic symmetry of Sp(4) Model M8+. Core dissolution width Gamma_def ~ (M_def / (4 pi)) * (M_def / Lambda_conf)^...
    # Conservative dimensional estimate via dim-6 operator at Lambda_conf = 10 TeV:
    # Gamma_def ~ (1 / (64 pi^3)) * M_def^5 / Lambda_conf^4 -> actually for M_def > Lambda_conf, prompt strong decay!
    M_def_nom = 13.380e3  # GeV
    tau_prompt = HBAR_GEVS / (0.1 * M_def_nom)  # O(0.1 M_def) strong dissolution width
    print(f"  Microscopic Sp(4) status: Z_2 is an IR coset artifact (even chi-number, hypercolor singlet).")
    print(f"  Prompt strong-sector dissolution above Lambda_conf=10 TeV: tau_def ~ {tau_prompt:.2e} s (<< t_BBN ~ 1 s -> ZERO relic danger!)")

    # ==========================================================================
    # 2-PANEL PUBLICATION FIGURE: STEMS_Colored_pNGB_LQ_Z2.pdf
    # ==========================================================================
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9.5, "axes.labelsize": 10.5,
        "axes.titlesize": 10.8, "legend.fontsize": 8.0, "axes.linewidth": 0.9,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.45))

    # Panel (a): SU(7)/SO(7) pNGB mass spectrum vs bare m_chi_l (at f_H = 1.00 TeV, m_chi_q = 150 GeV)
    m_cl_grid = np.linspace(0.0, 900.0, 200)
    m8_arr, m6_arr, mlq_arr, ms0_arr = [], [], [], []
    for mcl in m_cl_grid:
        m8, m6, mlq, ms0 = gmor_spectrum(1000.0, 150.0, float(mcl), mac_boost=1.0)
        m8_arr.append(m8); m6_arr.append(m6); mlq_arr.append(mlq); ms0_arr.append(ms0)

    ax1.plot(m_cl_grid, m6_arr, color="#047857", ls="-.", lw=2.0, label=r"Color sextet $\pi_6$ ($\mathbf{6}_{4/3}$)")
    ax1.plot(m_cl_grid, m8_arr, color="#1d4ed8", ls="--", lw=2.0, label=r"Color octet $\pi_8$ ($\mathbf{8}_0$)")
    ax1.plot(m_cl_grid, mlq_arr, color="#b91c1c", ls="-", lw=2.3, label=r"Scalar leptoquark $\phi_{\mathrm{LQ}}$ ($\mathbf{3}_{2/3}$)")
    ax1.plot(m_cl_grid, ms0_arr, color="#7c3aed", ls=":", lw=2.0, label=r"Neutral singlet $s_0$ ($\mathbf{1}_0$)")
    ax1.axhline(1.50, color="#64748b", ls=":", lw=1.2, label=r"LHC Run-2 LQ/octet floor ($\sim 1.5{-}1.8\,\mathrm{TeV}$)")
    ax1.axvline(550.0, color="#334155", ls="--", lw=1.0, alpha=0.7)
    ax1.text(565.0, 0.55, r"Benchmark" + "\n" + r"$m_{\chi_l}=550\,\mathrm{GeV}$", fontsize=8.0, color="#334155")
    ax1.set_xlim(0.0, 900.0)
    ax1.set_ylim(0.3, 2.7)
    ax1.set_xlabel(r"Bare leptonic hyperfermion mass $m_{\chi_l}$ [GeV] ($m_{\chi_q}=150\,\mathrm{GeV}$)")
    ax1.set_ylabel(r"$SU(7)/SO(7)$ pNGB Mass [TeV]")
    ax1.set_title(r"(a) Colored pNGB & Leptoquark Spectrum ($f_H = 1.00\,\mathrm{TeV}$)")
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True)

    # Panel (b): Proton lifetime tau(p -> K+ nu) vs effective diquark-leptoquark coupling |lam_LQ * lam_QQ|
    lam_grid = np.logspace(-36, -10, 300)
    tau_185 = np.array([proton_lifetime_yr(l, m_lq_ref) for l in lam_grid])
    ax2.loglog(lam_grid, tau_185, color="#1d4ed8", lw=2.2, label=rf"$p \to K^+\nu$ ($m_{{\phi_{{\mathrm{{LQ}}}}}}={m_lq_ref/1e3:.2f}\,\mathrm{{TeV}}$)")
    ax2.axhline(TAU_SK_YR, color="#b91c1c", ls="--", lw=1.8, label=r"Super-K bound ($\tau > 5.9\times 10^{33}\,\mathrm{yr}$)")
    ax2.axhspan(1e10, TAU_SK_YR, color="#fee2e2", alpha=0.45)

    # Mark key physics points
    ax2.plot(lam_pc_unprotected, tau_unprotected, "o", color="#b91c1c", ms=6.5, zorder=6,
             label=r"Unprotected PC ($\sim 10^{-13}$, excluded)")
    ax2.plot(lam_planck_B, tau_planck_B, "D", color="#047857", ms=6.5, zorder=6,
             label=r"$U(1)_B$-protected + Planck ($\sim 10^{-28}$, safe)")

    ax2.set_xlim(1e-32, 1e-10)
    ax2.set_ylim(1e10, 1e55)
    ax2.set_xlabel(r"Effective coupling $|\lambda_{\mathrm{LQ}}^{u\nu}\,\lambda_{QQ}^{ds}|$")
    ax2.set_ylabel(r"Proton lifetime $\tau(p \to K^+\nu)$ [yr]")
    ax2.set_title(r"(b) $\phi_{\mathrm{LQ}}$ Proton-Decay Audit & $U(1)_B$ Protection")
    ax2.grid(True, which="both", ls=":", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True)

    fig.tight_layout(pad=1.5)
    fig.savefig("STEMS_Colored_pNGB_LQ_Z2.pdf", format="pdf", bbox_inches="tight")
    plt.close()
    print("\nSaved figure: STEMS_Colored_pNGB_LQ_Z2.pdf")


if __name__ == "__main__":
    main()

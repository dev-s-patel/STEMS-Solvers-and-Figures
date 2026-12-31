import numpy as np
from scipy.integrate import solve_bvp, trapezoid
from scipy.linalg import eigh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
# STEMS v2 — PILLAR 1: NON-PERTURBATIVE SOLITON BARRIERS & c_+ STABILITY
# Locked SCALE M8+ inputs (canonical ChPT/Skyrme normalization):
#   f_H in [1.00, 1.25] TeV (lower LHC edge 0.85 TeV), e_S = 5.45, g = 0.6529
# ==============================================================================
F_H_LIST = (850.0, 1000.0, 1250.0)   # GeV
F_H_NOM = 1000.0                     # GeV
E_S = 5.45
G_EW = 0.6529
M_ETA_NOM = 508.0                    # GeV (from SCALE Table 5 at f_H = 1.00 TeV)
HBAR_GEVS = 6.582119569e-25          # GeV * s


def solve_custodial_hedgehog(xi_min=1e-3, xi_max=25.0, n_pts=400):
    """Solve canonical S^3 custodial hedgehog BVP (F_S in [0, pi])."""
    def ode(x, y):
        F, Fp = y[0], y[1]
        sF = np.sin(F)
        num = -2.0 * x * Fp - np.sin(2.0 * F) * (Fp**2 - 1.0 - (sF**2) / (x**2))
        den = x**2 + 2.0 * (sF**2)
        return np.vstack([Fp, num / den])

    def bc(ya, yb):
        return np.array([
            ya[0] - xi_min * ya[1] - np.pi,
            xi_max * yb[1] + 2.0 * yb[0],
        ])

    x_init = np.geomspace(xi_min, xi_max, n_pts)
    F_init = 2.0 * np.arctan(1.0 / x_init)
    Fp_init = -2.0 / (1.0 + x_init**2)
    sol = solve_bvp(ode, bc, x_init, np.vstack([F_init, Fp_init]), tol=1e-9, max_nodes=20000)
    assert sol.success, sol.message
    return sol


def solve_gauged_su2_skyrmion(g_ew=G_EW, e_s=E_S, xi_min=1e-3, xi_max=25.0, n_pts=350):
    """Solve coupled gauged SU(2)_L Skyrmion BVP for (F(xi), a(xi))."""
    gamma = (e_s / g_ew) ** 2

    def ode(x, y):
        F, Fp, a, ap = y[0], y[1], y[2], y[3]
        sF = np.sin(F)
        s2F = np.sin(2.0 * F)
        S = a**2 - 2.0 * a * sF**2 + sF**2
        dS_dF = (1.0 - 2.0 * a) * s2F
        dS_da = 2.0 * (a - sF**2)
        dS_dx = dS_dF * Fp + dS_da * ap
        Fpp = (dS_dF * (1.0 + Fp**2 + S / x**2) - (2.0 * x + 2.0 * dS_dx) * Fp) / (x**2 + 2.0 * S)
        app = (2.0 * a * (1.0 - a) * (1.0 - 2.0 * a) / x**2
               + dS_da * (1.0 + Fp**2 + S / x**2) / (8.0 * gamma))
        return np.vstack([Fp, Fpp, ap, app])

    def bc(ya, yb):
        return np.array([
            ya[0] - xi_min * ya[1] - np.pi,
            xi_max * yb[1] + 2.0 * yb[0],
            xi_min * ya[3] - 2.0 * ya[2],
            yb[2],
        ])

    x_init = np.geomspace(xi_min, xi_max, n_pts)
    F_init = 2.0 * np.arctan(1.0 / x_init)
    Fp_init = -2.0 / (1.0 + x_init**2)
    a_init = 0.01 * (x_init**2) / (1.0 + x_init**3)
    ap_init = np.gradient(a_init, x_init)
    sol = solve_bvp(ode, bc, x_init, np.vstack([F_init, Fp_init, a_init, ap_init]), tol=1e-7, max_nodes=20000)
    assert sol.success, sol.message
    return sol


def main():
    # 1. Custodial S^3 hedgehog baseline
    sol_h = solve_custodial_hedgehog()
    xi = np.geomspace(1e-3, 25.0, 2000)
    F, Fp = sol_h.sol(xi)
    sF = np.sin(F)

    I2 = trapezoid(0.5 * (xi**2 * Fp**2 + 2.0 * sF**2), xi)
    I4 = trapezoid(0.5 * (2.0 * sF**2 * Fp**2 + (sF**4) / (xi**2)), xi)
    E_cl_dimless = I2 + I4
    Q_top = trapezoid(-(2.0 / np.pi) * sF**2 * Fp, xi)

    print("=== 1. CUSTODIAL S^3 BASELINE (CANONICAL ChPT/SKYRME NORMALIZATION) ===")
    print(f"  a = -F'(0) = {-Fp[0]:.5f} | Q = {Q_top:.6f} | I2 = {I2:.5f} | I4 = {I4:.5f} | I2/I4 = {I2/I4:.6f}")
    print(f"  E_cl = {E_cl_dimless:.5f} * (4 pi f_H / e_S) = {E_cl_dimless * 4.0 * np.pi / E_S:.4f} * f_H")
    for fH in F_H_LIST:
        M_cl = E_cl_dimless * (4.0 * np.pi / E_S) * fH / 1000.0
        print(f"    f_H = {fH:4.0f} GeV | M_cl(S^3) = {M_cl:.3f} TeV | Lambda_core = {E_S*fH/1000.0:.2f} TeV")

    # 2. S^5 Unwinding Path E(alpha) & Exact Transverse Negative Mode
    I_eta_int = trapezoid(0.5 * xi**2 * (1.0 - np.cos(F))**2, xi)
    lam_core_nom = E_S * F_H_NOM
    mu_eta_sq = (M_ETA_NOM / lam_core_nom) ** 2
    alpha_grid = np.linspace(0.0, 0.5 * np.pi, 300)
    E_unwind = (I2 * np.cos(alpha_grid)**2 + I4 * np.cos(alpha_grid)**4
                + mu_eta_sq * I_eta_int * (np.sin(alpha_grid) * np.cos(alpha_grid))**2)
    E_unwind_TeV = E_unwind * (4.0 * np.pi / E_S) * (F_H_NOM / 1000.0)

    N_sl = 350
    x_sl = np.linspace(0.02, 15.0, N_sl)
    dx = x_sl[1] - x_sl[0]
    F_sl, Fp_sl = sol_h.sol(x_sl)
    sF_sl = np.sin(F_sl)
    P_perp = x_sl**2 + 2.0 * sF_sl**2
    Q_perp = (-(x_sl**2 * Fp_sl**2 + 2.0 * sF_sl**2)
              - 2.0 * (2.0 * sF_sl**2 * Fp_sl**2 + sF_sl**4 / x_sl**2)
              + mu_eta_sq * x_sl**2)
    W_perp = P_perp.copy()
    M_dim = N_sl - 1
    H_mat = np.zeros((M_dim, M_dim))
    W_mat = np.diag(W_perp[:M_dim])
    P_half = 0.5 * (P_perp[:-1] + P_perp[1:])
    for i in range(M_dim):
        if i == 0:
            H_mat[i, i] = P_half[0] / dx**2 + Q_perp[0]
            H_mat[i, i + 1] = -P_half[0] / dx**2
        else:
            H_mat[i, i] = (P_half[i - 1] + P_half[i]) / dx**2 + Q_perp[i]
            H_mat[i, i - 1] = -P_half[i - 1] / dx**2
            if i + 1 < M_dim:
                H_mat[i, i + 1] = -P_half[i] / dx**2
    evals_perp, evecs_perp = eigh(H_mat, W_mat)
    lam_neg = float(evals_perp[0])
    omega_unwind_TeV = np.sqrt(-lam_neg) * lam_core_nom / 1000.0
    tau_unwind_s = HBAR_GEVS / (omega_unwind_TeV * 1000.0)
    m_eta_stab_TeV = np.sqrt((2.0 * I2 + 4.0 * I4) / (2.0 * I_eta_int)) * lam_core_nom / 1000.0

    print("\n=== 2. S^5 UNWINDING BARRIER & TRANSVERSE TACHYONIC MODE (pi_3(S^5)=0) ===")
    print(f"  Number of negative transverse modes : {int(np.sum(evals_perp < 0))}")
    print(f"  Lowest transverse eigenvalue        : lambda_perp,0 = {lam_neg:.5f}")
    print(f"  Unwinding rate |omega_perp|         : {omega_unwind_TeV:.2f} TeV (tau_unwind ~ {tau_unwind_s:.2e} s)")
    print(f"  m_eta needed to stabilize S^3 in S^5: > {m_eta_stab_TeV:.2f} TeV (vs physical m_eta = {M_ETA_NOM/1000:.3f} TeV)")

    # 3. SCALE c_+ < 0 Radiative Gradient Instability & Dispersion Positivity Audit
    ratio_A = (2.0 * sF**2 + 6.0 * xi**2 * Fp**2) / (xi**2 + 2.0 * sF**2)
    idx_max = int(np.argmax(ratio_A))
    kappa_loc_crit = -1.0 / ratio_A[idx_max]
    c_minus_0 = 1.0 / (64.0 * E_S**2)
    dc_plus = -1.0 / (512.0 * np.pi**2)
    dc_minus = +1.0 / (1536.0 * np.pi**2)
    l_fH = np.log(np.sqrt(5.0))
    l_mW = np.log(2236.07 / 80.379)
    kp_fH = (dc_plus * l_fH) / (c_minus_0 + dc_minus * l_fH)
    kp_mW = (dc_plus * l_mW) / (c_minus_0 + dc_minus * l_mW)
    # Integrating out a heavy real singlet scalar S (M_S = 4 f_H, c_S = 1) in Euclidean static energy
    # gives NEGATIVE shift Delta c_+^(S) = Delta c_-^(S) = -c_S^2 f_H^2 / (256 M_S^2) < 0 (per positivity l_1+l_2 > 0)!
    dc_scalar_E = -1.0 / (256.0 * 16.0)
    kp_scalar_0 = dc_scalar_E / (c_minus_0 + dc_scalar_E)
    kp_scalar_fH = (dc_scalar_E + dc_plus * l_fH) / (c_minus_0 + dc_scalar_E + dc_minus * l_fH)

    print("\n=== 3. SCALE c_+ < 0 GRADIENT INSTABILITY & O(d^4) EFT BREAKDOWN ===")
    print(f"  Global O(d^4) positivity (all F')     : kappa_p = c_+/c_- >= 0 (forbidden by UV positivity l_1+l_2 > 0)")
    print(f"  Local hedgehog convexity failure      : kappa_p^loc = {kappa_loc_crit:.4f} (at xi = {xi[idx_max]:.3f})")
    print(f"  Pure-Skyrme RG drift at k = f_H       : c_+ = {dc_plus*l_fH:+.3e}, kappa_p = {kp_fH:+.4f} [O(d^4) BREAKDOWN]")
    print(f"  Pure-Skyrme RG drift at k = m_W       : c_+ = {dc_plus*l_mW:+.3e}, kappa_p = {kp_mW:+.4f} [O(d^4) BREAKDOWN]")
    print(f"  Integrated-out scalar (M_S=4f_H,c_S=1): Delta c_+^(S) = {dc_scalar_E:+.3e} => kappa_p(0)={kp_scalar_0:+.4f}, kappa_p(f_H)={kp_scalar_fH:+.4f}")
    print("  Resolution: retain dynamical scalar S (bounded-below potential) and/or O(d^6) sextic B_mu B^mu stabilizer.")

    # 4. Coupled SU(2)_L Gauged Skyrmion Barrier
    sol_g = solve_gauged_su2_skyrmion(g_ew=G_EW, e_s=E_S)
    Fg, Fpg, ag, apg = sol_g.sol(xi)
    sFg = np.sin(Fg)
    Sg = ag**2 - 2.0 * ag * sFg**2 + sFg**2
    gamma_ym = (E_S / G_EW) ** 2
    E_g_chiral = trapezoid(0.5 * xi**2 * Fpg**2 + Sg, xi)
    E_g_skyrme = trapezoid(Sg * Fpg**2 + 0.5 * Sg**2 / xi**2, xi)
    E_g_ym = trapezoid(gamma_ym * (4.0 * apg**2 + 8.0 * ag**2 * (1.0 - ag)**2 / xi**2), xi)
    E_g_tot = E_g_chiral + E_g_skyrme + E_g_ym
    screen_pct = 100.0 * (E_cl_dimless - E_g_tot) / E_cl_dimless

    g_ratios = np.linspace(0.05, 0.80, 12)
    E_ratios = []
    for gr in g_ratios:
        sg_i = solve_gauged_su2_skyrmion(g_ew=gr * E_S, e_s=E_S)
        fi, fpi, ai, api = sg_i.sol(xi)
        si = ai**2 - 2.0 * ai * np.sin(fi)**2 + np.sin(fi)**2
        gi = (1.0 / gr) ** 2
        ei = trapezoid(0.5 * xi**2 * fpi**2 + si + si * fpi**2 + 0.5 * si**2 / xi**2
                       + gi * (4.0 * api**2 + 8.0 * ai**2 * (1.0 - ai)**2 / xi**2), xi)
        E_ratios.append(ei / E_cl_dimless)

    print("\n=== 4. FULL GAUGED SU(2)_L SKYRME BARRIER (g = 0.6529, e_S = 5.45) ===")
    print(f"  gamma_YM = (e_S / g)^2 = {gamma_ym:.3f}, max gauge profile a_max = {np.max(ag):.5f}")
    print(f"  Ungauged E_cl = {E_cl_dimless:.5f} | Gauged E_tot = {E_g_tot:.5f} (screening = -{screen_pct:.3f}%)")
    print(f"  Breakdown: E_2 = {E_g_chiral:.5f}, E_4 = {E_g_skyrme:.5f}, E_YM = {E_g_ym:.5f}")
    for fH in F_H_LIST:
        M_g = E_g_tot * (4.0 * np.pi / E_S) * fH / 1000.0
        print(f"    f_H = {fH:4.0f} GeV => M_barrier(SU(2)_L gauged) = {M_g:.3f} TeV")

    # ==========================================================================
    # 4-PANEL PUBLICATION FIGURE: STEMS_Soliton_Barriers_cPlus.pdf
    # ==========================================================================
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9.5, "axes.labelsize": 10.5,
        "axes.titlesize": 10.8, "legend.fontsize": 7.8, "axes.linewidth": 0.9,
    })
    fig, axs = plt.subplots(2, 2, figsize=(11.2, 8.2))

    # (a) S^5 unwinding path E(alpha)
    axs[0, 0].plot(alpha_grid / (0.5 * np.pi), E_unwind_TeV, color="#b91c1c", lw=2.2,
                   label=r"$S^5$ unwinding path ($f_H=1.00\,\mathrm{TeV}$, $m_\eta=508\,\mathrm{GeV}$)")
    axs[0, 0].plot(0.0, E_unwind_TeV[0], "o", color="#1d4ed8", ms=6,
                   label=rf"Custodial $S^3$ saddle ({E_unwind_TeV[0]:.2f} TeV)")
    axs[0, 0].set_xlabel(r"Unwinding coordinate $\alpha / (\pi/2)$ ($S^3 \to$ vacuum)")
    axs[0, 0].set_ylabel(r"Barrier Energy $E(\alpha)$ [TeV]")
    axs[0, 0].set_title(r"(a) Exact $S^5$ Unwinding Path ($\pi_3(S^5) = 0$)")
    axs[0, 0].grid(True, ls=":", alpha=0.45)
    axs[0, 0].legend(loc="upper right", frameon=True)

    # (b) Transverse tachyonic eigenmode chi_0(xi)
    chi0 = evecs_perp[:, 0]
    if chi0[0] < 0:
        chi0 = -chi0
    chi0 = chi0 / np.max(np.abs(chi0))
    axs[0, 1].plot(x_sl[:-1], chi0, color="#b91c1c", lw=2.2,
                   label=rf"Tachyonic mode $\lambda_{{\perp,0}}={lam_neg:.2f}$ ($|\omega_\perp|={omega_unwind_TeV:.2f}\,\mathrm{{TeV}}$)")
    axs[0, 1].plot(x_sl[:-1], F_sl[:-1] / np.pi, color="#1d4ed8", ls="--", lw=1.7,
                   label=r"Background hedgehog $F_S(\xi)/\pi$")
    axs[0, 1].set_xlim(0.0, 6.0)
    axs[0, 1].set_xlabel(r"Dimensionless radius $\xi = e_S f_H r$")
    axs[0, 1].set_ylabel(r"Normalized amplitude")
    axs[0, 1].set_title(r"(b) Transverse $h/\eta$ Unwinding Eigenmode")
    axs[0, 1].grid(True, ls=":", alpha=0.45)
    axs[0, 1].legend(loc="upper right", frameon=True)

    # (c) c_+ < 0 Legendre convexity & O(d^4) EFT breakdown (true Euclidean scalar sign)
    l_grid = np.linspace(0.0, 3.6, 300)
    kp_pure = (dc_plus * l_grid) / (c_minus_0 + dc_minus * l_grid)
    kp_scalar = (dc_scalar_E + dc_plus * l_grid) / (c_minus_0 + dc_scalar_E + dc_minus * l_grid)
    axs[1, 0].axhspan(-1.65, 0.0, color="#fee2e2", alpha=0.50,
                      label=r"Unitary positivity region ($\ell_1+\ell_2>0 \Rightarrow \kappa_+<0$)")
    axs[1, 0].axhline(kappa_loc_crit, color="#991b1b", ls="--", lw=1.5,
                      label=rf"Local $\mathcal{{O}}(\partial^4)$ convexity failure ($\kappa_+^{{\mathrm{{loc}}}}={kappa_loc_crit:.3f}$)")
    axs[1, 0].plot(l_grid, kp_pure, color="#b91c1c", lw=2.2,
                   label=r"Pure Skyrme ray ($c_+(\Lambda_{\mathrm{match}})=0$)")
    axs[1, 0].plot(l_grid, kp_scalar, color="#7c3aed", ls="-.", lw=2.0,
                   label=r"Integrated-out scalar ($\Delta c_+^{(S)}=-2.44\times 10^{-4}$)")
    axs[1, 0].axvline(l_fH, color="#475569", ls=":", lw=1.2)
    axs[1, 0].text(l_fH + 0.06, 0.07, r"$k=f_H$", fontsize=8.5, color="#475569")
    axs[1, 0].axvline(l_mW, color="#475569", ls=":", lw=1.2)
    axs[1, 0].text(l_mW - 0.42, 0.07, r"$k=m_W$", fontsize=8.5, color="#475569")
    axs[1, 0].set_xlim(0.0, 3.6)
    axs[1, 0].set_ylim(-1.60, 0.22)
    axs[1, 0].set_xlabel(r"IR RG time $l = \ln(\Lambda_{\mathrm{match}} / k)$")
    axs[1, 0].set_ylabel(r"Quartic ratio $\kappa_+(l) = c_+(l)/c_-(l)$")
    axs[1, 0].set_title(r"(c) $c_+ < 0$ Breakdown of Truncated $\mathcal{O}(\partial^4)$ EFT")
    axs[1, 0].grid(True, ls=":", alpha=0.45)
    axs[1, 0].legend(loc="lower left", fontsize=7.3, frameon=True)

    # (d) SU(2)_L gauge screening vs g / e_S
    axs[1, 1].plot(g_ratios, E_ratios, "o-", color="#1d4ed8", lw=2.0, ms=4.5,
                   label=r"Coupled $SU(2)_L$ gauged Skyrmion $E_{\mathrm{gauged}}/E_{\mathrm{cl}}$")
    axs[1, 1].axvline(G_EW / E_S, color="#b91c1c", ls="--", lw=1.5,
                      label=rf"Physical $g/e_S={G_EW/E_S:.3f}$ ($-{screen_pct:.2f}\%$ shift)")
    axs[1, 1].set_xlabel(r"Gauge-to-Skyrme coupling ratio $g / e_S$")
    axs[1, 1].set_ylabel(r"Normalized barrier energy $E_{\mathrm{gauged}} / E_{\mathrm{cl}}$")
    axs[1, 1].set_title(r"(d) $SU(2)_L$ Gauge Screening of Custodial Barrier")
    axs[1, 1].grid(True, ls=":", alpha=0.45)
    axs[1, 1].legend(loc="lower left", frameon=True)

    fig.tight_layout(pad=1.5)
    fig.savefig("STEMS_Soliton_Barriers_cPlus.pdf", format="pdf", bbox_inches="tight")
    plt.close()
    print("\nSaved figure: STEMS_Soliton_Barriers_cPlus.pdf")


if __name__ == "__main__":
    main()

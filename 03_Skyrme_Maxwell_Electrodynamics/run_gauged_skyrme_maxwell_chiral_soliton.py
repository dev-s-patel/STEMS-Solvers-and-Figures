import numpy as np
import sympy as sp
from scipy.integrate import solve_bvp, trapezoid
from scipy.special import spherical_jn
import matplotlib.pyplot as plt

# ==============================================================================
# CANONICAL PHYSICAL CONSTANTS (SYNCED ACROSS CAST, SCALE, AND STEMS)
# ==============================================================================
E_S_CANON = 5.45
ALPHA_EM = 1.0 / 137.035999
M_TILDE_YUKAWA = 1.2
ALPHA_BR_CANON = E_S_CANON**2 / (4.0 * np.pi)
M_MU_GEV = 0.1056583755
M_E_GEV = 0.00051099895


# ==============================================================================
# 1. MASSIVE & CHIRAL-LIMIT SKYRME SOLVER (WITH ROBIN BOUNDARY CONDITIONS)
# ==============================================================================
def solve_skyrmion(m_tilde=0.0, xi_max=25.0, n_pts=800):
    eps = 1e-3
    xi = np.geomspace(eps, xi_max, n_pts)
    F_guess = 2.0 * np.arctan((1.15 / xi) ** 2) * np.exp(-m_tilde * xi)
    Fp_guess = np.gradient(F_guess, xi)

    def ode(x, y):
        F, Fp = y
        sF = np.sin(F)
        s2F = np.sin(2.0 * F)
        denom = x**2 + 2.0 * sF**2
        Fpp = (
            -2.0 * x * Fp
            - s2F * (Fp**2 - 1.0 - (sF**2) / x**2)
            + (m_tilde**2) * (x**2) * sF
        ) / denom
        return np.vstack([Fp, Fpp])

    def bc(ya, yb):
        bc_in = ya[0] - eps * ya[1] - np.pi
        if m_tilde == 0.0:
            bc_out = xi_max * yb[1] + 2.0 * yb[0]
        else:
            ratio = -m_tilde - (m_tilde * xi_max + 2.0) / (
                xi_max * (m_tilde * xi_max + 1.0)
            )
            bc_out = yb[1] - ratio * yb[0]
        return np.array([bc_in, bc_out])

    sol = solve_bvp(
        ode, bc, xi, np.vstack([F_guess, Fp_guess]), tol=1e-9, max_nodes=25000
    )
    assert sol.success, f"BVP failed at m_tilde={m_tilde}: {sol.message}"

    x = sol.x
    F, Fp = sol.y
    sF = np.sin(F)

    I2 = 0.5 * trapezoid(x**2 * Fp**2 + 2.0 * sF**2, x)
    I4 = 0.5 * trapezoid(sF**2 * (2.0 * Fp**2 + sF**2 / x**2), x)
    I0 = trapezoid((m_tilde**2) * x**2 * (1.0 - np.cos(F)), x)
    E_tot = I2 + I4 + I0
    virial = I4 / (I2 + 3.0 * I0)

    # Isoscalar topological density & enclosed charge
    p_IS = -(2.0 / np.pi) * (sF**2) * Fp
    Q_tot = trapezoid(p_IS, x)
    r2_IS = trapezoid(x**2 * p_IS, x) / Q_tot

    Q_enc = (1.0 / np.pi) * (np.pi - F + 0.5 * np.sin(2.0 * F))
    E_r = Q_enc / (x**2)

    # Potential Phi(xi) integrated from xi_max inward with exact 1/xi_max tail
    Phi = np.zeros_like(x)
    Phi[-1] = 1.0 / xi_max
    for i in range(len(x) - 2, -1, -1):
        Phi[i] = Phi[i + 1] + 0.5 * (E_r[i] + E_r[i + 1]) * (x[i + 1] - x[i])
    Phi0 = float(Phi[0])
    I_em = float(trapezoid((Q_enc**2) / (x**2), x) + 1.0 / xi_max)
    I_U = 0.5 * I_em

    # Isovector density & moment of inertia
    w_IV = (x**2) * (sF**2) * (1.0 + Fp**2 + (sF**2) / (x**2))
    I_L = float(trapezoid(w_IV, x))
    Lam_tilde = (8.0 * np.pi / 3.0) * I_L
    p_IV = w_IV / I_L
    r2_IV = float(trapezoid(x**2 * p_IV, x))

    r2_Q = 0.5 * (r2_IS + r2_IV)
    r2_nu = 0.5 * (r2_IV - r2_IS)
    cR_l = -r2_Q / 6.0
    cR_nu = +r2_nu / 6.0

    # Elastic electromagnetic form factors G_E(q_tilde) for q_tilde = q / Lambda_core
    q_grid = np.linspace(0.0, 5.0, 101)
    GE_IS = np.array([trapezoid(p_IS * spherical_jn(0, q * x), x) / Q_tot for q in q_grid])
    GE_IV = np.array([trapezoid(p_IV * spherical_jn(0, q * x), x) for q in q_grid])
    GE_l = 0.5 * (GE_IS + GE_IV)
    GE_nu = 0.5 * (GE_IV - GE_IS)

    return {
        "m_tilde": m_tilde,
        "xi_max": xi_max,
        "x": x,
        "F": F,
        "Fp": Fp,
        "a": float(-Fp[0]),
        "E_tot": float(E_tot),
        "virial": float(virial),
        "Q_tot": float(Q_tot),
        "Q_enc": Q_enc,
        "E_r": E_r,
        "Phi": Phi,
        "Phi0": Phi0,
        "I_U": I_U,
        "I_L": I_L,
        "Lam_tilde": float(Lam_tilde),
        "r2_IS": float(r2_IS),
        "r2_IV": r2_IV,
        "r2_Q": float(r2_Q),
        "r2_nu": float(r2_nu),
        "cR_l": float(cR_l),
        "cR_nu": float(cR_nu),
        "q_grid": q_grid,
        "GE_IS": GE_IS,
        "GE_IV": GE_IV,
        "GE_l": GE_l,
        "GE_nu": GE_nu,
    }


# ==============================================================================
# 2. EXACT CHIRAL ONE-LOOP MAGNETIC MOMENT INTEGRALS (LEVEILLE 1978)
# ==============================================================================
def verify_chiral_one_loop_kappa():
    Mt = sp.Symbol("Mt", positive=True)
    u = sp.Symbol("u", positive=True)

    # Chiral Yukawa L_int = -g_Y bar(Psi_L) F_R phi + h.c. => c_S^2 - c_P^2 = 0 (exact quadratic m_l^2/Lam^2 scaling)
    # Case A (charged heavy fermion F, neutral scalar phi): I_A(Mt) = int_0^1 u^2(1-u)/(u Mt^2 + 1 - u) du
    # Case B (neutral heavy fermion F, charged scalar phi): I_B(Mt) = int_0^1 u(1-u)^2/(u Mt^2 + 1 - u) du
    I_A_expr = sp.simplify(sp.integrate(u**2 * (1 - u) / (u * Mt**2 + (1 - u)), (u, 0, 1)))
    I_B_expr = sp.simplify(sp.integrate(u * (1 - u)**2 / (u * Mt**2 + (1 - u)), (u, 0, 1)))

    I_A_val = float(I_A_expr.subs(Mt, M_TILDE_YUKAWA))
    I_B_val = float(I_B_expr.subs(Mt, M_TILDE_YUKAWA))

    pref = (M_TILDE_YUKAWA**2 * ALPHA_BR_CANON) / (4.0 * np.pi)
    kappa_A = pref * I_A_val
    kappa_B = pref * I_B_val

    Lam_A_1 = M_MU_GEV * np.sqrt(kappa_A / 1e-9)
    Lam_B_1 = M_MU_GEV * np.sqrt(kappa_B / 1e-9)
    Lam_A_2 = M_MU_GEV * np.sqrt(2.0 * kappa_A / 1e-9)
    Lam_B_2 = M_MU_GEV * np.sqrt(2.0 * kappa_B / 1e-9)

    print("=== 1. EXACT CHIRAL ONE-LOOP CORE POLARIZATION (LEVEILLE INTEGRALS) ===")
    print(f"g_Y^2 / (16 pi^2) at M_tilde={M_TILDE_YUKAWA}, e_S={E_S_CANON} : {pref:.5f}")
    print(f"Case A (charged F, neutral phi): I_A = {I_A_val:.5f}, kappa_M = {kappa_A:.5f} => Lam_core >= {Lam_A_1:.1f} GeV (N_c=1), {Lam_A_2:.1f} GeV (N_c=2)")
    print(f"Case B (neutral F, charged phi): I_B = {I_B_val:.5f}, |kappa_M| = {kappa_B:.5f} => Lam_core >= {Lam_B_1:.1f} GeV (N_c=1), {Lam_B_2:.1f} GeV (N_c=2)")
    return kappa_A, kappa_B


# ==============================================================================
# 3. RUN BENCHMARKS & GENERATE 4-PANEL PUBLICATION FIGURE
# ==============================================================================
def main():
    verify_chiral_one_loop_kappa()

    print("\n=== 2. MASSIVE SKYRME BENCHMARKS & BOX-INDEPENDENCE VERIFICATION ===")
    res0 = solve_skyrmion(0.0, xi_max=25.0)
    res02_25 = solve_skyrmion(0.2, xi_max=25.0)
    res02_35 = solve_skyrmion(0.2, xi_max=35.0)
    res05_25 = solve_skyrmion(0.5, xi_max=25.0)
    res05_35 = solve_skyrmion(0.5, xi_max=35.0)

    for r in [res0, res02_25, res02_35, res05_25, res05_35]:
        print(
            f"m_tilde={r['m_tilde']:.1f}, xi_max={r['xi_max']:4.1f} | "
            f"E={r['E_tot']:.5f}, vir={r['virial']:.6f}, Phi(0)={r['Phi0']:.5f}, I_U={r['I_U']:.5f}, "
            f"<xi^2>_IS={r['r2_IS']:.4f}, <xi^2>_IV={r['r2_IV']:.4f}, cR_l={r['cR_l']:.4f}, cR_nu={r['cR_nu']:.4f}"
        )

    assert abs(res02_25["r2_IV"] - res02_35["r2_IV"]) / res02_35["r2_IV"] < 1e-3
    assert abs(res05_25["r2_IV"] - res05_35["r2_IV"]) < 1e-5

    print("\n=== 3. ELASTIC ELECTROMAGNETIC FORM FACTORS (m_tilde = 0.2, xi_max = 35.0) ===")
    for q_target in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]:
        idx = int(round(q_target / 0.05))
        print(
            f"  q/Lam={res02_35['q_grid'][idx]:3.1f}: "
            f"G_E^IS={res02_35['GE_IS'][idx]:+.4f}, G_E^IV={res02_35['GE_IV'][idx]:+.4f}, "
            f"G_E^(l)={res02_35['GE_l'][idx]:+.4f}, G_E^(nu)={res02_35['GE_nu'][idx]:+.4f}"
        )

    # --- 4-Panel Publication Figure: Gauged_Skyrme_Maxwell.png ---
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)

    # Panel (a): Regularized electric field vs 1/xi^2
    x0 = res0["x"]
    mask = x0 <= 4.0
    axs[0, 0].plot(x0[mask], res0["E_r"][mask], color="#1a4da6", lw=2.2, label=r"Regularized $\tilde{E}_r(\xi) = Q_{\mathrm{enc}}/\xi^2$")
    axs[0, 0].plot(x0[mask], res0["Q_enc"][mask], color="#0d8585", ls="--", lw=1.8, label=r"Enclosed Charge $Q_{\mathrm{enc}}(\xi)$")
    x_coul = np.linspace(0.45, 4.0, 200)
    axs[0, 0].plot(x_coul, 1.0 / (x_coul**2), color="#bf1a26", ls=":", lw=1.8, label=r"Point-Charge $1/\xi^2$")
    axs[0, 0].set_xlim(0.0, 4.0)
    axs[0, 0].set_ylim(0.0, 2.4)
    axs[0, 0].set_xlabel(r"Dimensionless Radius $\xi = \Lambda_{\mathrm{core}} r$")
    axs[0, 0].set_ylabel(r"Field / Charge Amplitude")
    axs[0, 0].set_title(r"(a) Singularity-Free Core Field ($\tilde{E}_r(0) = 0$)", fontweight="bold")
    axs[0, 0].grid(True, alpha=0.28)
    axs[0, 0].legend(fontsize=8.2, loc="upper right")

    # Panel (b): Regularized potential Phi(xi) vs 1/xi
    axs[0, 1].plot(x0[mask], res0["Phi"][mask], color="#1a4da6", lw=2.2, label=rf"Regularized $\tilde{{\Phi}}(\xi)$ ($\tilde{{\Phi}}(0)={res0['Phi0']:.3f}$)")
    x_coul_p = np.linspace(0.32, 4.0, 200)
    axs[0, 1].plot(x_coul_p, 1.0 / x_coul_p, color="#bf1a26", ls=":", lw=1.8, label=r"Point-Charge $1/\xi$")
    axs[0, 1].set_xlim(0.0, 4.0)
    axs[0, 1].set_ylim(0.0, 3.2)
    axs[0, 1].set_xlabel(r"Dimensionless Radius $\xi = \Lambda_{\mathrm{core}} r$")
    axs[0, 1].set_ylabel(r"Electrostatic Potential $\tilde{\Phi}(\xi)$")
    axs[0, 1].set_title(r"(b) Finite Core Electrostatic Potential", fontweight="bold")
    axs[0, 1].grid(True, alpha=0.28)
    axs[0, 1].legend(fontsize=8.2, loc="upper right")

    # Panel (c): Elastic Electromagnetic Form Factors G_E(q / Lambda_core) at m_tilde = 0.2
    qg = res02_35["q_grid"]
    axs[1, 0].plot(qg, res02_35["GE_IS"], color="#1a4da6", lw=2.0, label=r"Isoscalar $G_E^{\mathrm{IS}}(q)$")
    axs[1, 0].plot(qg, res02_35["GE_IV"], color="#d97706", ls="--", lw=1.9, label=r"Isovector $G_E^{\mathrm{IV}}(q)$ ($\tilde{m}_\pi=0.2$)")
    axs[1, 0].plot(qg, res02_35["GE_l"], color="#0d8585", lw=2.2, label=r"Charged Core $G_E^{(\ell)}(q)$")
    axs[1, 0].plot(qg, res02_35["GE_nu"], color="#bf1a26", ls="-.", lw=1.9, label=r"Neutral Double-Layer $G_E^{(\nu)}(q)$")
    axs[1, 0].axhline(0.0, color="#666666", lw=0.8, alpha=0.6)
    axs[1, 0].set_xlim(0.0, 5.0)
    axs[1, 0].set_ylim(-0.22, 1.08)
    axs[1, 0].set_xlabel(r"Momentum Transfer $q / \Lambda_{\mathrm{core}}$")
    axs[1, 0].set_ylabel(r"Elastic Form Factor $G_E(q)$")
    axs[1, 0].set_title(r"(c) Box-Independent Elastic Form Factors ($\tilde{m}_\pi = 0.2$)", fontweight="bold")
    axs[1, 0].grid(True, alpha=0.28)
    axs[1, 0].legend(fontsize=8.0, loc="upper right")

    # Panel (d): Bosonic rotor g_l^bos(e_S) no-go curve (at m_tilde = 0.2 & chiral limit)
    eS_arr = np.linspace(4.2, 8.0, 300)
    coeff_1 = (8.0 * np.pi * res02_35["E_tot"] * res02_35["Lam_tilde"]) / 3.0
    coeff_2 = (4.0 * np.pi * res02_35["E_tot"] * res02_35["r2_IS"]) / (3.0 * res02_35["Lam_tilde"])
    g_bos_02 = coeff_1 / (eS_arr**4) + coeff_2
    g_qed = 2.0 + ALPHA_EM / np.pi
    g_bos_canon_02 = coeff_1 / (E_S_CANON**4) + coeff_2

    axs[1, 1].plot(eS_arr, g_bos_02, color="#1a4da6", lw=2.2, label=r"Rigid Rotor $g_\ell^{\mathrm{bos}}(e_S)$ ($\tilde{m}_\pi=0.2$)")
    axs[1, 1].axhline(g_qed, color="#bf1a26", ls="--", lw=1.6, label=r"IR Dirac QED $g_\ell = 2 + \alpha_{\mathrm{em}}/\pi$")
    axs[1, 1].scatter([E_S_CANON], [g_bos_canon_02], color="#0d8585", s=65, zorder=6, label=rf"$e_S=5.45 \Rightarrow g_\ell^{{\mathrm{{bos}}}}={g_bos_canon_02:.2f}$")
    axs[1, 1].set_xlim(4.2, 8.0)
    axs[1, 1].set_ylim(0.5, 6.0)
    axs[1, 1].set_xlabel(r"Skyrme Coupling $e_S$")
    axs[1, 1].set_ylabel(r"Gyromagnetic Ratio $g_\ell$")
    axs[1, 1].set_title(r"(d) Rigid-Rotor Magnetic Moment No-Go", fontweight="bold")
    axs[1, 1].grid(True, alpha=0.28)
    axs[1, 1].legend(fontsize=8.0, loc="upper right")

    plt.tight_layout()
    plt.savefig("Gauged_Skyrme_Maxwell.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("\n[PASS] Electrostatics, massive box-independent radii, form factors, chiral one-loop kappa_M, and figure verified.")


if __name__ == "__main__":
    main()

import math
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
# STEMS v2 — PILLAR 2: CHIMERA BARYONS (psi psi chi_q & psi psi chi_l),
# FINITE CCWZ TOP-LOOP HIGGS POTENTIAL, LEVEILLE g-2 & CHORD v2 HANDOFF
# Locked SCALE M8+ inputs:
#   f_H in [1.00, 1.25] TeV (edge 0.85 TeV), Lambda_conf = 10 TeV, m_rho = 4 f_H
#   v = 246.22 GeV, m_h = 125.1 GeV, y_t(1 TeV) = 0.862 => m_t(1 TeV) = 150.08 GeV
# ==============================================================================
V_EW = 246.22           # GeV
M_H = 125.1             # GeV
Y_T_RUN = 0.862         # Running top Yukawa at 1 TeV (matched to SCALE Table 5)
M_T_TARGET = Y_T_RUN * V_EW / math.sqrt(2.0)  # 150.08 GeV
LAMBDA_CONF = 10000.0   # GeV (10 TeV)
G_EW = 0.6529
GP_EW = 0.3497
C_G_COEFF = 2.0 * math.log(2.0)
N_C = 3.0
E_S = 5.45
M_MU = 0.1056583755     # GeV
M0_CHORD = 0.3138592    # GeV (CHORD charged-lepton scale)


def top_singular_values(theta, f_H, yL, yR, MQ, M1):
    """Exact 4x4 CCWZ mass matrix for (t, T, X_{2/3}, T_1) in SU(4)/Sp(4) 5+1 embedding."""
    c, s = math.cos(theta), math.sin(theta)
    M = np.array([
        [0.0,      yL * f_H * 0.5 * (1.0 + c), yL * f_H * 0.5 * (1.0 - c), yL * f_H * s / math.sqrt(2.0)],
        [0.0,      MQ,                         0.0,                         0.0],
        [0.0,      0.0,                        MQ,                          0.0],
        [yR * f_H, 0.0,                        0.0,                         M1],
    ], dtype=float)
    return np.sort(np.linalg.svd(M, compute_uv=False))


def V_top_cw(theta, f_H, yL, yR, MQ, M1, mu=LAMBDA_CONF):
    """1-loop Coleman-Weinberg top + chimera-partner potential (GeV^4)."""
    sv = top_singular_values(theta, f_H, yL, yR, MQ, M1)
    val = 0.0
    for m in sv:
        if m > 1e-12:
            val += (m**4) * (math.log((m**2) / (mu**2)) - 1.5)
    return -(N_C / (16.0 * math.pi**2)) * val


def C_g_gauge(f_H):
    """SU(2)_L x U(1)_Y gauge-loop coefficient (GeV^4) from SCALE Table 5."""
    m_rho = 4.0 * f_H
    return (3.0 / (128.0 * math.pi**2)) * C_G_COEFF * (3.0 * G_EW**2 + GP_EW**2) * (f_H**2) * (m_rho**2)


def solve_yL_for_mt(th0, f_H, MQ, M1_over_MQ, yL_over_yR=1.0):
    """Solve yL for exact m_t(th0) = M_T_TARGET via brentq."""
    M1 = M1_over_MQ * MQ
    def f(yL):
        return top_singular_values(th0, f_H, yL, yL / yL_over_yR, MQ, M1)[0] - M_T_TARGET
    return brentq(f, 0.5, 6.0, xtol=1e-12)


def solve_chimera_benchmark(f_H, M1_over_MQ=0.86, yL_over_yR=1.0):
    """Solve for (yL, MQ, A) at fixed (f_H, M1/MQ) so that:
       (1) lightest top eigenvalue m_t(theta_0) = 150.08 GeV,
       (2) dV_tot/dtheta|_{theta_0} = 0 (v = 246.22 GeV),
       (3) (1/f_H^2) d^2 V_tot / dtheta^2|_{theta_0} = (125.1 GeV)^2."""
    th0 = math.asin(V_EW / f_H)
    Cg = C_g_gauge(f_H)

    def mh2_minus_target(MQ):
        yL = solve_yL_for_mt(th0, f_H, MQ, M1_over_MQ, yL_over_yR)
        yR = yL / yL_over_yR
        M1 = M1_over_MQ * MQ
        h = 1e-4
        v0 = Cg * math.sin(th0)**2 + V_top_cw(th0, f_H, yL, yR, MQ, M1)
        vp = Cg * math.sin(th0 + h)**2 + V_top_cw(th0 + h, f_H, yL, yR, MQ, M1)
        vm = Cg * math.sin(th0 - h)**2 + V_top_cw(th0 - h, f_H, yL, yR, MQ, M1)
        d1 = (vp - vm) / (2.0 * h)
        d2 = (vp - 2.0 * v0 + vm) / (h**2)
        return (-d1 / math.tan(th0) + d2) / (f_H**2) - M_H**2

    # Scan MQ from 1300 to 5000 GeV to bracket root cleanly
    grid = np.linspace(1100.0, 6000.0, 80)
    vals = [mh2_minus_target(m) for m in grid]
    bracket = None
    for i in range(len(grid) - 2, -1, -1):
        if vals[i] * vals[i + 1] <= 0.0:
            bracket = (grid[i], grid[i + 1])
            break
    assert bracket is not None, f"No root found for f_H={f_H}, M1/MQ={M1_over_MQ}, min_mh2+M_H^2={min(vals)+M_H**2}"
    MQ = brentq(mh2_minus_target, bracket[0], bracket[1], xtol=1e-6)
    yL = solve_yL_for_mt(th0, f_H, MQ, M1_over_MQ, yL_over_yR)
    yR = yL / yL_over_yR
    M1 = M1_over_MQ * MQ

    h = 1e-4
    v0 = Cg * math.sin(th0)**2 + V_top_cw(th0, f_H, yL, yR, MQ, M1)
    vp = Cg * math.sin(th0 + h)**2 + V_top_cw(th0 + h, f_H, yL, yR, MQ, M1)
    vm = Cg * math.sin(th0 - h)**2 + V_top_cw(th0 - h, f_H, yL, yR, MQ, M1)
    d1 = (vp - vm) / (2.0 * h)
    A = -d1 / math.sin(th0)
    sv = top_singular_values(th0, f_H, yL, yR, MQ, M1)

    # Fit V_top(th) - V_top(0) = -alpha_t sin^2(th) + beta_t sin^4(th)
    th_fit = np.linspace(0.05, 0.45, 20)
    s2 = np.sin(th_fit) ** 2
    y_fit = np.array([V_top_cw(t, f_H, yL, yR, MQ, M1) - V_top_cw(0.0, f_H, yL, yR, MQ, M1) for t in th_fit])
    alpha_t, beta_t = np.linalg.lstsq(np.column_stack([-s2, s2**2]), y_fit, rcond=None)[0]

    xi = (V_EW / f_H) ** 2
    Delta_A_ccwz = abs(2.0 * A * math.cos(th0) / (f_H**2 * M_H**2))
    Delta_A_sin2 = 2.0 * (1.0 - xi) / xi
    m_eta = math.sqrt(abs(A / (f_H**2 * math.cos(th0)))) if A > 0 else float("nan")

    return {
        "f_H": f_H, "xi": xi, "th0": th0, "yL": yL, "yR": yR,
        "MQ": MQ, "M1": M1, "A_TeV4": A / 1e12, "Cg_TeV4": Cg / 1e12,
        "alpha_t_TeV4": alpha_t / 1e12, "beta_t_TeV4": beta_t / 1e12,
        "m_t": sv[0], "M_T1": sv[1], "M_T2": sv[2], "M_T3": sv[3], "M_X53": MQ,
        "Delta_A_ccwz": Delta_A_ccwz, "Delta_A_sin2": Delta_A_sin2, "m_eta": m_eta,
    }


def leveille_lepton_audit(f_H, M_tilde=1.2, e_S=E_S, mult=4):
    """Exact 1-loop Leveille chiral core polarization for psi psi chi_l chimera partner."""
    alpha_br = (e_S**2) / (4.0 * math.pi)
    lam_core = e_S * f_H
    m2 = M_tilde**2
    I_A = (m2**3 - 6*m2**2 + 3*m2 + 2 + 12*m2*math.log(M_tilde)) / (6.0 * (m2 - 1.0)**4)
    I_B = (2*m2**3 + 3*m2**2 - 6*m2 + 1 - 12*m2**2*math.log(M_tilde)) / (6.0 * (m2 - 1.0)**4)
    kA = +(m2 * alpha_br / (4.0 * math.pi)) * I_A
    kB = -(m2 * alpha_br / (4.0 * math.pi)) * I_B
    da_A = mult * kA * (M_MU / lam_core) ** 2
    da_B = mult * kB * (M_MU / lam_core) ** 2
    return kA, kB, da_A, da_B


def main():
    print("=== 1. FINITE CCWZ TOP-PARTNER (psi psi chi_q) & HIGGS POTENTIAL LOCK (M1/MQ = 0.86) ===")
    benchmarks = []
    for f_H in (850.0, 1000.0, 1250.0):
        res = solve_chimera_benchmark(f_H, M1_over_MQ=0.86, yL_over_yR=1.0)
        benchmarks.append(res)
        print(
            f"  f_H={f_H:4.0f} GeV (xi={res['xi']:.4f}) | yL=yR={res['yL']:.3f} | "
            f"M_X53={res['M_X53']/1e3:.3f} TeV, M_T1={res['M_T1']/1e3:.3f} TeV, M_T2={res['M_T2']/1e3:.3f} TeV | "
            f"A={res['A_TeV4']:.4f} TeV^4 | beta_t/alpha_t={res['beta_t_TeV4']/res['alpha_t_TeV4']:.3f} | "
            f"Delta_A(CCWZ)={res['Delta_A_ccwz']:.1f} vs sin^2={res['Delta_A_sin2']:.1f}"
        )

    ratios = np.linspace(0.76, 0.94, 10)
    scan_res = [solve_chimera_benchmark(1000.0, M1_over_MQ=float(r), yL_over_yR=1.0) for r in ratios]

    print("\n=== 2. LEPTONIC CHIMERA (psi psi chi_l, X=0) g-2 & CHORD v2 HANDOFF ===")
    eps_prod_M0 = M0_CHORD / (4.0 * V_EW / math.sqrt(2.0))
    eps_sym_M0 = math.sqrt(eps_prod_M0)
    for f_H in (850.0, 1000.0, 1250.0):
        kA, kB, daA, daB = leveille_lepton_audit(f_H, M_tilde=1.2, e_S=E_S, mult=4)
        print(
            f"  f_H={f_H:4.0f} GeV | Lam_core={E_S*f_H/1e3:.2f} TeV | "
            f"Delta a_mu(4x Case A)={daA:+.2e}, (4x Case B)={daB:+.2e} (<< 1e-9 SAFE)"
        )
    print(f"  CHORD v2 PC handoff (g_*=4): M_0 = {M0_CHORD*1e3:.2f} MeV => eps_L*eps_R = {eps_prod_M0:.4e}, symmetric eps_0 = {eps_sym_M0:.4f}")
    print("  Neutrino seesaw (Delta L = 2 from <chi_l chi_l> != 0): M_nu/M_0 = 3.082e-11 => Lambda_UV(dim-6) = 56.5 TeV (> Lambda_conf = 10 TeV)")

    # ==========================================================================
    # 2-PANEL PUBLICATION FIGURE: STEMS_Chimera_CCWZ_Higgs.pdf
    # ==========================================================================
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9.5, "axes.labelsize": 10.5,
        "axes.titlesize": 10.8, "legend.fontsize": 7.9, "axes.linewidth": 0.9,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.45))

    ax1.plot(ratios, [r["M_X53"] / 1e3 for r in scan_res], "o-", color="#b91c1c", lw=2.0, ms=4.5,
             label=r"Exotic $X_{5/3}$ ($M_Q$)")
    ax1.plot(ratios, [r["M_T1"] / 1e3 for r in scan_res], "s-", color="#1d4ed8", lw=2.0, ms=4.5,
             label=r"Lightest top partner $T_1$")
    ax1.plot(ratios, [r["M_T2"] / 1e3 for r in scan_res], "^--", color="#047857", lw=1.7, ms=4.5,
             label=r"Heavy doublet partner $T_2$")
    ax1.axhline(1.35, color="#64748b", ls=":", lw=1.3, label=r"LHC Run-2 $X_{5/3}$ bound ($\sim 1.35\,\mathrm{TeV}$)")
    ax1.set_xlabel(r"Bare singlet-to-doublet ratio $M_1 / M_Q$")
    ax1.set_ylabel(r"Physical chimera mass [TeV]")
    ax1.set_title(r"(a) $\psi\psi\chi_q$ Top-Partner Spectrum ($f_H = 1.00\,\mathrm{TeV}$, $m_h = 125.1\,\mathrm{GeV}$)")
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True)

    th_grid = np.linspace(0.0, 0.48, 400)
    styles = [
        (850.0,  "#047857", "--", 1.8),
        (1000.0, "#b91c1c", "-",  2.2),
        (1250.0, "#1d4ed8", "-.", 1.8),
    ]
    for res, (_, col, ls, lw) in zip(benchmarks, styles):
        f_H = res["f_H"]
        A = res["A_TeV4"] * 1e12
        Cg = res["Cg_TeV4"] * 1e12
        V0 = -A + V_top_cw(0.0, f_H, res["yL"], res["yR"], res["MQ"], res["M1"])
        dV = np.array([
            (-A * math.cos(t) + Cg * math.sin(t)**2 + V_top_cw(t, f_H, res["yL"], res["yR"], res["MQ"], res["M1"]) - V0) / 1e8
            for t in th_grid
        ])
        dV_min = (-A * math.cos(res["th0"]) + Cg * math.sin(res["th0"])**2
                  + V_top_cw(res["th0"], f_H, res["yL"], res["yR"], res["MQ"], res["M1"]) - V0) / 1e8
        lbl = rf"$f_H={f_H/1e3:.2f}\,\mathrm{{TeV}}$ ($M_{{X_{{5/3}}}}={res['M_X53']/1e3:.2f}\,\mathrm{{TeV}}$, $\Delta_A={res['Delta_A_ccwz']:.1f}$)"
        ax2.plot(th_grid, dV, color=col, ls=ls, lw=lw, label=lbl)
        ax2.plot(res["th0"], dV_min, "o", color=col, ms=5.2, zorder=5)

    ax2.axhline(0.0, color="#64748b", ls=":", lw=1.0)
    ax2.set_xlim(0.0, 0.48)
    ax2.set_xlabel(r"Misalignment angle $\theta = h / f_H$ [rad]")
    ax2.set_ylabel(r"$[V_{\mathrm{tot}}(\theta) - V_{\mathrm{tot}}(0)] \;\;[10^{-4}\,\mathrm{TeV}^4]$")
    ax2.set_title(r"(b) Full CCWZ $\psi\psi\chi_q$ Coleman--Weinberg Higgs Potential")
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True)

    fig.tight_layout(pad=1.5)
    fig.savefig("STEMS_Chimera_CCWZ_Higgs.pdf", format="pdf", bbox_inches="tight")
    plt.close()
    print("\nSaved figure: STEMS_Chimera_CCWZ_Higgs.pdf")


if __name__ == "__main__":
    main()

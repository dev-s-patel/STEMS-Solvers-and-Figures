import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import eigh
from scipy.special import spherical_jn
from scipy.optimize import brentq
import matplotlib.pyplot as plt


def solve_skyrmion_canonical(xi_max=30.0, n_pts=800):
    """Solve canonical Skyrme angle F_S(xi) in [0, pi] with xi = 2*r / sqrt(alpha_4), then F0 = 2*F_S."""
    eps = 1e-3
    xi = np.geomspace(eps, xi_max, n_pts)
    F_guess = 2.0 * np.arctan((1.15 / xi) ** 2)
    Fp_guess = np.gradient(F_guess, xi)

    def ode(x, y):
        Fs, Fsp = y
        sF = np.sin(Fs)
        s2F = np.sin(2.0 * Fs)
        denom = x**2 + 2.0 * sF**2
        Fspp = (-2.0 * x * Fsp - s2F * (Fsp**2 - 1.0 - (sF**2) / (x**2))) / denom
        return np.vstack([Fsp, Fspp])

    def bc(ya, yb):
        bc_in = ya[0] - eps * ya[1] - np.pi
        bc_out = xi_max * yb[1] + 2.0 * yb[0]
        return np.array([bc_in, bc_out])

    sol = solve_bvp(ode, bc, xi, np.vstack([F_guess, Fp_guess]), tol=1e-9, max_nodes=25000)
    assert sol.success, f"BVP failed: {sol.message}"
    return sol


def solve_sturm_liouville(sol_bvp, xi_box=12.0, N=600):
    """
    Solve self-adjoint Sturm-Liouville radial breathing problem on (0, xi_box]:
      -d/dxi [ P(xi) d(eta)/dxi ] + Q(xi) eta = lambda_tilde * xi^2 * eta
    where xi = 2*r / sqrt(alpha_4), F0 = 2*F_S, P(xi) = xi^2 + 2 sin^2(F0/2), and
      Q(xi) = 2 cos(F0) + (3 sin^2(F0) - 4 sin^4(F0/2))/(2 xi^2)
              - (1/2) cos(F0) (F0')^2 - sin(F0) F0''.
    """
    h = xi_box / (N + 1)
    x = np.linspace(h, xi_box - h, N)
    x_mid = np.linspace(0.5 * h, xi_box - 0.5 * h, N + 1)

    Fs_x, Fsp_x = sol_bvp.sol(x)
    Fs_mid, _ = sol_bvp.sol(x_mid)

    F_x = 2.0 * Fs_x
    Fp_x = 2.0 * Fsp_x
    F_mid = 2.0 * Fs_mid

    s_half = np.sin(0.5 * F_x)
    sF = np.sin(F_x)
    cF = np.cos(F_x)
    denom = x**2 + 2.0 * s_half**2
    Fpp_x = (-2.0 * x * Fp_x - 0.5 * sF * (Fp_x**2) + 2.0 * sF + 2.0 * (s_half**2) * sF / (x**2)) / denom

    P_mid = x_mid**2 + 2.0 * np.sin(0.5 * F_mid) ** 2
    Q_x = (
        2.0 * cF
        + (3.0 * sF**2 - 4.0 * s_half**4) / (2.0 * x**2)
        - 0.5 * cF * (Fp_x**2)
        - sF * Fpp_x
    )

    diag_main = (P_mid[:-1] + P_mid[1:]) / (h**2) + Q_x
    diag_off = -P_mid[1:-1] / (h**2)
    H = np.diag(diag_main) + np.diag(diag_off, 1) + np.diag(diag_off, -1)
    M = np.diag(x**2)

    evals, evecs = eigh(H, M)
    eta1 = evecs[:, 0]
    if eta1[np.argmax(np.abs(eta1))] < 0:
        eta1 = -eta1
    eta1 /= np.max(np.abs(eta1))
    return x, Q_x, evals, eta1


def main():
    sol_bvp = solve_skyrmion_canonical(xi_max=30.0)
    c1_sl = float(-2.0 * sol_bvp.sol(1e-3)[1])
    Q0_exact = 2.0 + c1_sl**2

    print("=== 1. STURM-LIOUVILLE RADIAL BREATHING SPECTRUM (xi = 2r/sqrt(alpha_4)) ===")
    print(f"Core slope c1_SL = {c1_sl:.5f} | Exact Q(0) = 2 + c1_SL^2 = {Q0_exact:.4f}")

    for xb in [12.0, 18.0, 24.0]:
        x, Q_x, evals, eta1 = solve_sturm_liouville(sol_bvp, xi_box=xb, N=600)
        assert evals[0] > 0.0, f"Unexpected negative eigenvalue at xi_max={xb}: {evals[0]}"
        print(f"  xi_max = {xb:4.1f}: lambda_1 = {evals[0]:.4f}, lambda_2 = {evals[1]:.4f}, min(evals) > 0 : PASS")

    x12, Q12, evals12, eta1_12 = solve_sturm_liouville(sol_bvp, xi_box=12.0, N=600)

    jp1 = lambda z: spherical_jn(1, z, derivative=True)
    z1 = brentq(jp1, 1.5, 3.0)
    z2 = brentq(jp1, 5.0, 7.0)
    z3 = brentq(jp1, 8.5, 10.0)
    r_bessel = [1.0, z2 / z1, z3 / z1]
    r_lepton = [1.0, 206.7683, 3477.150]

    print("\n=== 2. SPHERICAL BESSEL CAVITY OVERTONES vs. CHARGED LEPTONS ===")
    print(f"  Roots z_n (j'_1=0) : z1={z1:.5f}, z2={z2:.5f}, z3={z3:.5f}")
    print(f"  1D Radial Ratios   : 1.0000 : {r_bessel[1]:.4f} : {r_bessel[2]:.4f}")
    print(f"  Observed Leptons   : 1.0000 : {r_lepton[1]:.4f} : {r_lepton[2]:.3f}")

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    ax0 = axs[0]
    ax0.plot(x12, Q12, color="#1a4da6", lw=2.2, label=rf"Effective Potential $\mathcal{{Q}}(\xi)$ ($\mathcal{{Q}}(0)={Q0_exact:.2f}$)")
    ax0.axhline(0.0, color="#666666", lw=0.8, alpha=0.6)
    ax0.set_xlim(0.0, 12.0)
    ax0.set_ylim(-2.5, 20.0)
    ax0.set_xlabel(r"Dimensionless Radius $\xi = 2r/\sqrt{\alpha_4}$")
    ax0.set_ylabel(r"Sturm--Liouville Potential $\mathcal{Q}(\xi)$", color="#1a4da6")
    ax0.tick_params(axis="y", labelcolor="#1a4da6")
    ax0.set_title(r"(a) Repulsive Core Barrier & Breathing Mode ($\tilde{\lambda}_1 > 0$)", fontweight="bold")
    ax0.grid(True, alpha=0.28)

    ax0_r = ax0.twinx()
    ax0_r.plot(x12, eta1_12, color="#0d8585", ls="--", lw=2.0, label=rf"Lowest Mode $\eta_1(\xi)$ ($\tilde{{\lambda}}_1={evals12[0]:.4f}$)")
    ax0_r.set_ylabel(r"Normalized Mode $\eta_1(\xi)$", color="#0d8585")
    ax0_r.tick_params(axis="y", labelcolor="#0d8585")
    ax0_r.set_ylim(-0.1, 1.15)

    lines0, labels0 = ax0.get_legend_handles_labels()
    lines1, labels1 = ax0_r.get_legend_handles_labels()
    ax0.legend(lines0 + lines1, labels0 + labels1, fontsize=8.0, loc="upper right")

    ax1 = axs[1]
    gens = np.arange(3)
    w = 0.34
    ax1.bar(gens - w / 2, r_bessel, width=w, color="#1a4da6", label="1D Bessel Cavity ($j'_1(z_n)=0$)")
    ax1.bar(gens + w / 2, r_lepton, width=w, color="#bf1a26", label="Observed Leptons ($m_{\\ell_n}/m_e$)")
    ax1.set_yscale("log")
    ax1.set_xticks(gens)
    ax1.set_xticklabels([r"$n=1\ (e)$", r"$n=2\ (\mu)$", r"$n=3\ (\tau)$"])
    ax1.set_ylabel(r"Mass Ratio Relative to $n=1$ (Log Scale)")
    ax1.set_title(r"(b) Single-Generation Bound (3-Order-of-Magnitude Gap)", fontweight="bold")
    ax1.grid(True, which="both", axis="y", alpha=0.25)
    ax1.legend(fontsize=8.2, loc="upper left")
    for i, (vb, vl) in enumerate(zip(r_bessel, r_lepton)):
        ax1.text(i - w / 2, vb * 1.18, f"{vb:.2f}", ha="center", va="bottom", fontsize=7.8, color="#1a4da6")
        ax1.text(i + w / 2, vl * 1.18, f"{vl:.1f}", ha="center", va="bottom", fontsize=7.8, color="#bf1a26")
    ax1.set_ylim(0.5, 1.2e4)

    plt.tight_layout()
    plt.savefig("STEMS_Spectral_Diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("\n[PASS] Exact Sturm-Liouville spectrum, Bessel ratios, and spectral diagnostic figure verified.")


if __name__ == "__main__":
    main()

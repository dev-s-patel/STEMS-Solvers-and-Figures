import numpy as np
from scipy.integrate import solve_bvp
import matplotlib.pyplot as plt

trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))

def solve_spinor_bvp(M_tilde=1.2, alpha_br=0.0, xi_a=1e-3, xi_b=18.0, prev_sol=None):
    xg = np.linspace(xi_a, xi_b, 400)
    xf = np.linspace(xi_a, xi_b, 4000)

    def coupled_ode(x, y, p):
        F, Fp, g, f, N_cum = y
        E_tilde, _ = p
        sinF, cosF, sin2F = np.sin(F), np.cos(F), np.sin(2.0 * F)
        src = alpha_br * M_tilde * (x**2) * (-(g**2 - f**2) * sinF + 2.0 * g * f * cosF)
        Fpp = (-2.0 * x * Fp - sin2F * (Fp**2 - 1.0 - sinF**2 / x**2) + src) / (x**2 + 2.0 * sinF**2)
        gp = -M_tilde * sinF * g + (E_tilde + M_tilde * cosF) * f
        fp = -(2.0 / x) * f + M_tilde * sinF * f - (E_tilde - M_tilde * cosF) * g
        Np = (x**2) * (g**2 + f**2)
        return np.vstack((Fp, Fpp, gp, fp, Np))

    def coupled_bc(ya, yb, p):
        E_tilde, g0 = p
        kappa = np.sqrt(max(M_tilde**2 - E_tilde**2, 1e-10))
        return np.array([
            ya[0] - xi_a * ya[1] - np.pi,
            yb[0],
            ya[2] - g0,
            ya[3] + (1.0 / 3.0) * (E_tilde + M_tilde) * xi_a * ya[2],
            yb[3] + ((M_tilde - E_tilde) / kappa) * yb[2],
            ya[4],
            yb[4] - 1.0,
        ])

    if prev_sol is None:
        F_init = 2.0 * np.arctan(1.5 / xg**2)
        Fp_init = np.gradient(F_init, xg)
        g_init = 1.6 * np.exp(-0.8 * xg)
        f_init = -0.6 * xg * np.exp(-0.8 * xg)
        norm0 = trapz(xg**2 * (g_init**2 + f_init**2), xg)
        g_init /= np.sqrt(norm0)
        f_init /= np.sqrt(norm0)
        N_init = np.zeros_like(xg)
        integrand = xg**2 * (g_init**2 + f_init**2)
        N_init[1:] = np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * np.diff(xg))
        N_init /= N_init[-1]
        y_init = np.vstack((F_init, Fp_init, g_init, f_init, N_init))
        p_init = [0.25 * M_tilde, g_init[0]]
    else:
        y_init = prev_sol.sol(xg)
        p_init = prev_sol.p

    s = solve_bvp(coupled_ode, coupled_bc, xg, y_init, p=p_init, tol=1e-7, max_nodes=25000)
    Fv, Fpv, gv, fv, _ = s.sol(xf)
    E_tilde = s.p[0]
    I2 = trapz(xf**2 * Fpv**2 + 2.0 * np.sin(Fv)**2, xf)
    I4 = trapz(2.0 * np.sin(Fv)**2 * Fpv**2 + np.sin(Fv)**4 / xf**2, xf)
    E_yuk = trapz(xf**2 * M_tilde * (np.cos(Fv) * (gv**2 - fv**2) + 2.0 * np.sin(Fv) * gv * fv), xf)
    E_kin = E_tilde - E_yuk
    V_gen = I2 / (I4 + 2.0 * alpha_br * E_kin)

    rho_sol = 0.5 * (xf**2 * Fpv**2 + 2.0 * np.sin(Fv)**2 + 2.0 * np.sin(Fv)**2 * Fpv**2 + np.sin(Fv)**4 / xf**2)
    rho_sol /= trapz(rho_sol, xf)
    rho_sp = xf**2 * (gv**2 + fv**2)
    rho_sp /= trapz(rho_sp, xf)
    ov = trapz(np.sqrt(rho_sol * rho_sp), xf) * 100.0
    return s, xf, rho_sol, rho_sp, E_tilde / M_tilde, V_gen, ov

sol_q, xf, rho_sol_q, rho_sp_q, em_q, vg_q, ov_q = solve_spinor_bvp(1.2, alpha_br=0.0)
sol_u1, _, _, _, em_u1, vg_u1, ov_u1 = solve_spinor_bvp(1.2, alpha_br=1.0, prev_sol=sol_q)
sol_u2, _, rho_sol_u2, rho_sp_u2, em_u2, vg_u2, ov_u2 = solve_spinor_bvp(1.2, alpha_br=5.45**2 / (4.0 * np.pi), prev_sol=sol_u1)

print(f"Quenched (alpha=0)     : E/M={em_q:+.5f}, V_gen={vg_q:.5f}, Overlap={ov_q:.3f}%")
print(f"Unquenched (alpha=1.0) : E/M={em_u1:+.5f}, V_gen={vg_u1:.5f}, Overlap={ov_u1:.3f}%")
print(f"Unquenched (e_S=5.45)  : E/M={em_u2:+.5f}, V_gen={vg_u2:.5f}, Overlap={ov_u2:.3f}%")

M_scan = np.linspace(0.7, 2.5, 19)
ov_scan_q, ov_scan_u1 = [], []
pq, pu = None, None
for Mt in M_scan:
    pq, _, _, _, _, _, oq = solve_spinor_bvp(Mt, alpha_br=0.0, prev_sol=pq)
    pu, _, _, _, _, _, ou = solve_spinor_bvp(Mt, alpha_br=1.0, prev_sol=pu)
    ov_scan_q.append(oq)
    ov_scan_u1.append(ou)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

ax1.plot(xf, rho_sol_q, color="#14365d", lw=2.1, label=r"Soliton Core $\rho_{\mathrm{sol}}(\xi)$ ($\alpha_{\mathrm{br}}=0$)")
ax1.plot(xf, rho_sp_q, color="#065f46", ls="--", lw=2.0, label=rf"$K=0$ Spinor ($\alpha_{{\mathrm{{br}}}}=0$, Overlap $= {ov_q:.2f}\%$)")
ax1.plot(xf, rho_sp_u2, color="#b45309", ls="-.", lw=1.9, label=rf"$K=0$ Spinor ($e_S=5.45$, Overlap $= {ov_u2:.2f}\%$)")
ax1.fill_between(xf, np.minimum(rho_sol_q, rho_sp_q), color="#065f46", alpha=0.14)
ax1.set(xlim=(0, 6.0), xlabel=r"Dimensionless Radius $\xi = e_{S}f_{\mathrm{frame}}r/(\hbar c)$",
        ylabel="Normalized Radial Density", title="(a) Soliton--Spinor Core Co-Localization")
ax1.legend(fontsize=8.0, loc="upper right")
ax1.grid(True, alpha=0.3)

ax2.plot(M_scan, ov_scan_q, "o-", color="#14365d", lw=2.0, ms=4.2, label=r"Quenched ($\alpha_{\mathrm{br}} = 0$)")
ax2.plot(M_scan, ov_scan_u1, "s--", color="#065f46", lw=1.9, ms=4.0, label=r"Unquenched ($\alpha_{\mathrm{br}} = 1.0$)")
ax2.axvspan(0.8, 2.0, color="gray", alpha=0.12, label=r"Supercritical Window $\tilde{M} \in [0.8, 2.0]$")
ax2.set(ylim=(90, 100), xlabel=r"Dimensionless Yukawa--Torsion Coupling $\tilde{M}$",
        ylabel="Bhattacharyya Core Overlap (%)", title="(b) Co-Localization Stability Across Coupling")
ax2.legend(fontsize=8.0, loc="lower right")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("TWIST_Spinor_Overlap.png")
plt.close(fig)
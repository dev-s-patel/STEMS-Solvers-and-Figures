import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import eigh
import matplotlib.pyplot as plt

xi_min, xi_max, N = 1e-3, 25.0, 1500
xi = np.linspace(xi_min, xi_max, N)

def bvp_ode(x, y):
    F, dF = y[0], y[1]
    fS, dfS = 0.5 * F, 0.5 * dF
    sinf, sin2f = np.sin(fS), np.sin(2.0 * fS)
    ddfS = (-2.0 * x * dfS - sin2f * (dfS**2 - 1.0 - sinf**2 / x**2)) / (x**2 + 2.0 * sinf**2)
    return np.vstack((dF, 2.0 * ddfS))

def bvp_bc(ya, yb):
    return np.array([
        ya[0] - xi_min * ya[1] - 2.0 * np.pi,
        yb[1] * xi_max + 2.0 * yb[0]
    ])

y0 = np.vstack((
    4.0 * np.arctan(1.5 / xi**2),
    -12.0 * xi / (xi**4 + 2.25)
))
sol = solve_bvp(bvp_ode, bvp_bc, xi, y0, tol=1e-8, max_nodes=15000)

def solve_sl_box(xi_box, n_pts):
    xb = np.linspace(0.05, xi_box, n_pts)
    hb = xb[1] - xb[0]
    Fb, dFb = sol.sol(xb)[0], sol.sol(xb)[1]
    ddFb = bvp_ode(xb, np.vstack((Fb, dFb)))[1]
    P_half = (xb[:-1] + 0.5 * hb)**2 + 2.0 * np.sin(0.25 * (Fb[:-1] + Fb[1:]))**2
    Q_pot = (
        2.0 * np.cos(Fb)
        + (3.0 * np.sin(Fb)**2 - 4.0 * np.sin(Fb / 2.0)**4) / (2.0 * xb**2)
        - np.cos(Fb) * dFb**2
        - np.sin(Fb) * ddFb
    )
    Mb = len(xb)
    Lb = np.zeros((Mb, Mb))
    for i in range(Mb):
        pl = P_half[i - 1] if i > 0 else xb[0]**2
        pr = P_half[i] if i < Mb - 1 else xb[-1]**2
        Lb[i, i] = (pl + pr) / hb**2 + Q_pot[i]
        if i > 0:
            Lb[i, i - 1] = -pl / hb**2
        if i < Mb - 1:
            Lb[i, i + 1] = -pr / hb**2
    evals, evecs = eigh(Lb, np.diag(xb**2))
    return xb, Q_pot, evals, evecs

x_int, Q_pot, evals, evecs = solve_sl_box(12.0, 800)
print(f"Lowest Sturm-Liouville breathing eigenvalues (xi_max=12.0): {evals[:4]}")

for xi_box in [12.0, 18.0, 24.0]:
    _, _, ev_box, _ = solve_sl_box(xi_box, int(800 * xi_box / 12.0))
    print(f"  xi_max = {xi_box:4.1f} -> lambda_1 = {ev_box[0]:.6f}")

eta_1 = evecs[:, 0]
if eta_1[np.argmax(np.abs(eta_1))] < 0:
    eta_1 = -eta_1
eta_1_scaled = 2.6 * (eta_1 / np.max(eta_1))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=300)

axes[0].plot(x_int, Q_pot, color="#14365d", lw=2.0, label=r"Effective Potential $\mathcal{Q}(\xi)$")
axes[0].plot(x_int, eta_1_scaled, color="#065f46", ls="--", lw=2.0,
             label=rf"Breathing Mode $\eta_1(\xi)$ ($\tilde{{\lambda}}_1 \approx {evals[0]:.4f}$)")
axes[0].axhline(2.0, color="gray", ls=":", lw=1.0, label=r"Asymptotic $\mathcal{Q}(\infty) = 2$")
axes[0].axhline(0.0, color="black", lw=0.8)
axes[0].set(xlim=(0, 12), ylim=(-2.4, 5.5),
            xlabel=r"$\xi = r/\sqrt{\alpha_4}$",
            ylabel=r"$\mathcal{Q}(\xi),\ \eta_1(\xi)$",
            title="(a) Sturm-Liouville Potential & Breathing Mode")
axes[0].legend(fontsize=8, loc="upper right")

gens = [1, 2, 3]
sm_log = np.log10([1.0, 206.7683, 3477.150])
bessel_log = np.log10([1.0, 2.8539, 4.4227])

axes[1].plot(gens, sm_log, "o-", color="#991b1b", lw=2.0, label="SM Leptons (1 : 206.77 : 3477.15)")
axes[1].plot(gens, bessel_log, "s--", color="#14365d", lw=2.0, label="1D Bessel Cavity (1 : 2.85 : 4.42)")
axes[1].set_xticks([1, 2, 3])
axes[1].set_xticklabels([r"$n=1\ (e)$", r"$n=2\ (\mu)$", r"$n=3\ (\tau)$"])
axes[1].set(ylim=(-0.2, 4.0),
            xlabel="Generation $n$",
            ylabel=r"$\log_{10}(m_n / m_1)$",
            title="(b) Bessel Catastrophe vs. Lepton Hierarchy")
axes[1].legend(fontsize=8, loc="upper left")

plt.tight_layout()
plt.savefig("TWIST_Spectral_Diagnostics.png")
plt.close(fig)
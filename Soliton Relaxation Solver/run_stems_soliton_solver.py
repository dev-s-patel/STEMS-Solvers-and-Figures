import numpy as np
from scipy.integrate import solve_bvp, trapezoid, cumulative_trapezoid
import matplotlib.pyplot as plt

alpha_4 = 1.0


def solve_stems_hedgehog(r_min=1e-4, r_max=100.0, n_grid=600, tol=1e-8):
    # Logarithmic mesh: uniform relative resolution dr/r across all scales
    r = np.geomspace(r_min, r_max, n_grid)

    # Solve in delta(r) = 2*pi - F(r) to avoid floating-point cancellation near F = 2*pi
    def ode_system(x, y):
        delta, ddelta = y[0], y[1]
        sin_d = np.sin(delta)
        sin_half = np.sin(delta / 2.0)
        sin_half_sq = sin_half**2

        A = x**2 + 0.5 * alpha_4 * sin_half_sq
        B = (
            -2.0 * x * ddelta
            - (alpha_4 * sin_d / 8.0) * (ddelta**2)
            + 2.0 * sin_d
            + (alpha_4 * sin_half_sq * sin_d) / (2.0 * x**2)
        )
        return np.vstack((ddelta, B / A))

    def boundary_conditions(ya, yb):
        # Equivalent to F(r_min) - r_min*F'(r_min) = 2*pi and r_max*F'(r_max) + 2*F(r_max) = 0
        bc_inner = ya[0] - r_min * ya[1]
        bc_outer = yb[1] * r_max + 2.0 * (yb[0] - 2.0 * np.pi)
        return np.array([bc_inner, bc_outer])

    r0 = 0.5
    y_guess = np.zeros((2, r.size))
    y_guess[0] = 4.0 * np.arctan(r / r0)
    y_guess[1] = 4.0 * r0 / (r**2 + r0**2)

    sol = solve_bvp(
        ode_system,
        boundary_conditions,
        r,
        y_guess,
        max_nodes=100000,
        tol=tol,
    )
    if not sol.success:
        raise RuntimeError(f"BVP solver failed: {sol.message}")
    return sol


# 1. Solve high-resolution ground-state profile
r_min, r_max = 1e-4, 100.0
sol = solve_stems_hedgehog(r_min=r_min, r_max=r_max, n_grid=800, tol=1e-8)

r_eval = np.geomspace(r_min, r_max, 30000)
delta_sol, ddelta_sol = sol.sol(r_eval)[0], sol.sol(r_eval)[1]
F_sol = 2.0 * np.pi - delta_sol
dF_sol = -ddelta_sol
sin_h = np.sin(delta_sol / 2.0)

c1_relaxed = -dF_sol[0]
rho_0 = 3.0 * (c1_relaxed**2) + (3.0 / 16.0) * alpha_4 * (c1_relaxed**4)

# Natural 1D reduced energy integrals (NO * 3.0 multiplier hack)
I2 = trapezoid(r_eval**2 * dF_sol**2 + 8.0 * sin_h**2, r_eval)
I4 = trapezoid(
    alpha_4 * (0.5 * sin_h**2 * dF_sol**2 + sin_h**4 / r_eval**2),
    r_eval,
)
M0_tilde = I2 + I4

# Exact topological winding number Q
Q_tot = -(1.0 / np.pi) * trapezoid(dF_sol * sin_h**2, r_eval)

# Volumetric energy density, cumulative charge, and Von Laue pressures
rho_r = (
    (dF_sol**2)
    + 8.0 * (sin_h**2) / (r_eval**2)
    + 0.5 * alpha_4 * (sin_h**2) * (dF_sol**2) / (r_eval**2)
    + alpha_4 * (sin_h**4) / (r_eval**4)
)

Q_r = -(1.0 / np.pi) * cumulative_trapezoid(dF_sol * sin_h**2, r_eval, initial=0.0)

p_r = (
    (dF_sol**2)
    - (8.0 * sin_h**2) / (r_eval**2)
    + (0.5 * alpha_4 * sin_h**2 * dF_sol**2) / (r_eval**2)
    - (alpha_4 * sin_h**4) / (r_eval**4)
)
p_perp = -(dF_sol**2) + (alpha_4 * sin_h**4) / (r_eval**4)
von_laue_residual = trapezoid((p_r + 2.0 * p_perp) * r_eval**2, r_eval)

r_half = r_eval[np.argmin(np.abs(Q_r - 0.5))]
C_inf = (r_eval[-1] ** 2) * F_sol[-1]

print("=== GROUND-STATE DIAGNOSTICS (alpha_4 = 1.0) ===")
print(f"Core Slope c1          : {c1_relaxed:.6f}")
print(f"Central Density rho_0  : {rho_0:.6f}")
print(f"I2 = {I2:.6f}, I4 = {I4:.6f}, Virial Ratio I2/I4 = {I2 / I4:.6f}")
print(f"Dimensionless Mass M0  : {M0_tilde:.4f}")
print(f"Total Winding Charge Q : {Q_tot:.6f}")
print(f"Half-Charge Radius r1/2: {r_half:.4f}")
print(f"Dipole Constant C_inf  : {C_inf:.4f}")
print(f"Von Laue Integral Res. : {von_laue_residual:.3e}\n")

# 2. Table 2: Mesh-refinement & inner-cutoff convergence
print("=== TABLE 2: MESH CONVERGENCE ===")
print(f"{'eps':<10} {'N':<6} {'c1':<10} {'rho_0':<12} {'I2/I4':<10} {'Q':<10}")
for eps, N in [(1e-1, 400), (1e-2, 600), (1e-2, 1200), (1e-3, 1500), (1e-4, 2000)]:
    s_conv = solve_stems_hedgehog(r_min=eps, r_max=100.0, n_grid=N, tol=1e-8)
    rg = np.geomspace(eps, 100.0, 30000)
    dg, ddg = s_conv.sol(rg)[0], s_conv.sol(rg)[1]
    dFg = -ddg
    shg = np.sin(dg / 2.0)
    c1g = -dFg[0]
    rho0g = 3.0 * (c1g**2) + (3.0 / 16.0) * alpha_4 * (c1g**4)
    i2g = trapezoid(rg**2 * dFg**2 + 8.0 * shg**2, rg)
    i4g = trapezoid(alpha_4 * (0.5 * shg**2 * dFg**2 + shg**4 / rg**2), rg)
    qg = -(1.0 / np.pi) * trapezoid(dFg * shg**2, rg)
    print(f"{eps:<10.1e} {N:<6d} {c1g:<10.4f} {rho0g:<12.4f} {i2g/i4g:<10.5f} {qg:<10.5f}")

# 3. Table 3: Radial profile values
print("\n=== TABLE 3: RADIAL STRUCTURE ===")
print(f"{'r':<8} {'F(r)':<10} {'F_prime':<11} {'rho_tilde':<12} {'Q(r)':<10} {'r^2 F(r)':<10}")
sample_radii = [0.01, 0.10, 0.25, 0.50, 1.00, 2.50, 5.00, 10.0, 25.0, 50.0]
for rs in sample_radii:
    idx = np.argmin(np.abs(r_eval - rs))
    print(
        f"{rs:<8.2f} {F_sol[idx]:<10.5f} {dF_sol[idx]:<11.5f} "
        f"{rho_r[idx]:<12.5f} {Q_r[idx]:<10.5f} {(rs**2)*F_sol[idx]:<10.4f}"
    )

# 4. Generate Figure 2 diagnostics
fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), dpi=300)

axes[0, 0].plot(r_eval, F_sol, color="#14365d", lw=2.0)
axes[0, 0].set(
    xlim=(0, 4.0),
    xlabel=r"$r/\sqrt{\alpha_4}$",
    ylabel=r"$F(r)$",
    title="(a) Chiral Profile",
)

axes[0, 1].plot(r_eval, rho_r, color="#14365d", lw=2.0, label=r"$\tilde{\rho}_E(r)$")
axes[0, 1].set(
    xlim=(0, 2.0),
    ylim=(0, rho_0 * 1.12),
    xlabel=r"$r/\sqrt{\alpha_4}$",
    ylabel=r"$\tilde{\rho}_E(r)$",
    title="(b) Core Energy Density",
)
axes[0, 1].legend()

axes[1, 0].plot(r_eval, Q_r, color="#065f46", lw=2.0)
axes[1, 0].set(
    xlim=(0, 4.0),
    ylim=(0, 1.05),
    xlabel=r"$r/\sqrt{\alpha_4}$",
    ylabel=r"$Q(r)$",
    title="(c) Topological Charge",
)

axes[1, 1].plot(r_eval, (r_eval**2) * p_r, color="#991b1b", lw=2.0)
axes[1, 1].axhline(0.0, color="gray", ls="--", lw=1.0)
axes[1, 1].set(
    xlim=(0, 4.0),
    xlabel=r"$r/\sqrt{\alpha_4}$",
    ylabel=r"$r^2 p_r(r)$",
    title="(d) Von Laue Pressure",
)

plt.tight_layout()
plt.savefig("STEMS_Soliton_Diagnostics.png")
plt.show()
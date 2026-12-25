"""Tapered bar in tension, modelled with linear two-node bar elements.

Each element has a constant cross-section, equal to the average over its length.
Units: N, mm, MPa.
"""
import matplotlib.pyplot as plt
import numpy as np

import plot_style

# Input values
L = 250  # total length [mm]
F = 1e3  # force on the last node [N]
E = 70e3  # elastic modulus [MPa]
W_START = 50  # width at the fixed end [mm]
W_END = 25  # width at the loaded end [mm]
T = 3.125  # thickness [mm]
# Boundary conditions: [node numbers (starting at 1)], [applied displacements in mm]
BC = np.array([[1], [0]])


class Shape:
    def __init__(self, length: float, n: int, w_1: float, w_end: float, t: float):
        self.length = length
        self.n = n
        self.w_1 = w_1
        self.w_end = w_end
        self.t = t
        self.sections = self.compute_sections()

    def compute_sections(self):
        """Cross-sectional area at the middle of each element."""
        middle = (np.arange(self.n) + 0.5) / self.n
        widths = self.w_1 + (self.w_end - self.w_1) * middle
        return widths * self.t


def calc_strain(u, L, n):
    return np.diff(u) / (L / n)


def calc_stress(strain, E):
    return strain * E


def solve_with_bc(K, load, BC):
    """Solve K u = load with prescribed displacements at the nodes in BC."""
    fixed = BC[0].astype(int) - 1
    free = np.setdiff1d(np.arange(len(load)), fixed)
    u = np.zeros(len(load))
    u[fixed] = BC[1]
    rhs = load[free] - K[np.ix_(free, fixed)] @ u[fixed]
    u[free] = np.linalg.solve(K[np.ix_(free, free)], rhs)
    return u


def calc_disp(L, n, F, E, BC, w_1=W_START, w_end=W_END, t=T):
    """Return the nodal displacements, and the strain and stress in each element."""
    bar = Shape(L, n, w_1, w_end, t)
    k = bar.sections * E / (L / n)
    # Stiffness matrix
    K = np.zeros((n + 1, n + 1))
    for i in range(n):
        K[i:i + 2, i:i + 2] += k[i] * np.array([[1, -1], [-1, 1]])
    # Load vector
    load = np.zeros(n + 1)
    load[-1] = F
    u = solve_with_bc(K, load, BC)
    strain = calc_strain(u, L, n)
    return u, strain, calc_stress(strain, E)


def exact_displacement(x, L, F, E, w_1=W_START, w_end=W_END, t=T):
    """Exact solution of E A(x) u' = F with u(0) = 0."""
    slope = (w_1 - w_end) / L
    return F / (E * t * slope) * np.log(w_1 / (w_1 - slope * x))


def main():
    exact = exact_displacement(L, L, F, E)
    n = 4
    u, strain, stress = calc_disp(L, n, F, E, BC)
    for el in range(n):
        print(f"Stress in element {el + 1}: {stress[el]:.2f} MPa")
    print(f"Displacement of the last node: {u[-1]:.5f} mm (exact: {exact:.5f} mm)")

    elements = np.array([1, 2, 4, 8, 16, 32, 64])
    error = [abs(calc_disp(L, i, F, E, BC)[0][-1] / exact - 1) for i in elements]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    x = np.linspace(0, L, 200)
    ax1.plot(x, exact_displacement(x, L, F, E) * 1e3, color=plot_style.INK, label="Exact")
    ax1.plot(np.linspace(0, L, n + 1), u * 1e3, "o--", color=plot_style.BLUE, label=f"FEM, {n} elements")
    ax1.set(xlabel="Position along the bar [mm]", ylabel="Displacement [µm]", title="Displacement")
    ax1.legend()
    ax2.loglog(elements, error, "o-", color=plot_style.BLUE, label="FEM")
    plot_style.reference_slope(ax2, elements, error[-1], 2)
    plot_style.element_ticks(ax2, elements)
    ax2.set(ylabel="Relative error at the loaded end", title="Convergence")
    ax2.legend()
    plot_style.save(fig, "tapered_bar.png")


if __name__ == "__main__":
    main()

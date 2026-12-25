"""Bar under a distributed axial load, modelled with quadratic three-node elements.

The bar is fixed at x = 0 and free at x = L, with an axial load of a + b x per unit length.
Units: N, mm, MPa.
"""
import matplotlib.pyplot as plt
import numpy as np

import plot_style

# Input values
L = 500  # total length [mm]
AREA = 120  # cross-sectional area [mm^2]
E = 70e3  # elastic modulus [MPa]
A_LOAD = 13.0  # constant part of the load, a [N/mm]
B_LOAD = 0.13  # slope of the load, b [N/mm^2]


def stiffness_matrix_element(elastic_module, surface, l):
    A = np.array([[7, -8, 1], [-8, 16, -8], [1, -8, 7]])
    return elastic_module * surface / (3 * l) * A


def assemble_global_stiffness_matrix(nelem, ltot, elastic_module, surface):
    n = 2 * nelem + 1  # neighbouring elements share a node
    K_global = np.zeros((n, n))
    for elem in range(nelem):
        nodes = slice(2 * elem, 2 * elem + 3)
        K_global[nodes, nodes] += stiffness_matrix_element(elastic_module, surface, ltot / nelem)
    return K_global


def load_vector_shape_functions(coeff_a, coeff_b, nelem, ltot):
    """Integral of each shape function times the load a + b x."""
    l = ltot / nelem
    load = np.zeros(2 * nelem + 1)
    for elem in range(nelem):
        q_start = coeff_a + coeff_b * elem * l
        q_end = q_start + coeff_b * l
        load[2 * elem:2 * elem + 3] += l / 6 * np.array([q_start, 2 * (q_start + q_end), q_end])
    return load


def quadratic_elements_problem(ltot, surface, elastic_module, coeff_a, coeff_b, nelem):
    """Nodal displacements of the bar, with the first node fixed."""
    F = load_vector_shape_functions(coeff_a, coeff_b, nelem, ltot)
    K = assemble_global_stiffness_matrix(nelem, ltot, elastic_module, surface)
    u = np.zeros(2 * nelem + 1)
    u[1:] = np.linalg.solve(K[1:, 1:], F[1:])
    return u


def interpolate(sol, ltot, nelem, number_points=500):
    """Displacement between the nodes, from the shape functions of each element."""
    s = np.linspace(0, 1, number_points)  # position within an element
    shape = np.array([(1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1)])
    x = np.concatenate([(elem + s) * ltot / nelem for elem in range(nelem)])
    u = np.concatenate([sol[2 * elem:2 * elem + 3] @ shape for elem in range(nelem)])
    return x, u


def true_displacement(x, coeff_a, coeff_b, surface, elastic_module, ltot):
    return (x * (coeff_a * ltot + coeff_b * ltot ** 2 / 2)
            - coeff_a / 2 * x ** 2 - coeff_b / 6 * x ** 3) / (surface * elastic_module)


def solve_and_compare(nelem):
    """Positions, computed displacement, exact displacement and their RMS difference."""
    sol = quadratic_elements_problem(L, AREA, E, A_LOAD, B_LOAD, nelem)
    x, u = interpolate(sol, L, nelem)
    u_true = true_displacement(x, A_LOAD, B_LOAD, AREA, E, L)
    return x, u, u_true, np.sqrt(np.mean((u - u_true) ** 2))


def main():
    elements = np.array([1, 2, 4, 8, 16, 32])
    error = [solve_and_compare(i)[3] for i in elements]
    for i, err in zip(elements, error):
        print(f"{i:3d} elements: RMS error {err:.2e} mm")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    x, u, u_true, _ = solve_and_compare(1)
    ax1.plot(x, u_true, color=plot_style.INK, label="Exact")
    ax1.plot(x, u, "--", color=plot_style.BLUE, label="FEM, 1 element")
    ax1.set(xlabel="Position along the bar [mm]", ylabel="Displacement [mm]", title="Displacement")
    ax1.legend()
    ax2.loglog(elements, error, "o-", color=plot_style.BLUE, label="FEM")
    plot_style.reference_slope(ax2, elements, error[-1], 3)
    plot_style.element_ticks(ax2, elements)
    ax2.set(ylabel="RMS error [mm]", title="Convergence")
    ax2.legend()
    plot_style.save(fig, "quadratic_bar.png")


if __name__ == "__main__":
    main()

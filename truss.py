"""Plane truss of pin-jointed bars, for any geometry, load and supports.

Units: N, mm, MPa. Nodes and degrees of freedom are numbered from 1 in the input:
node i has degrees of freedom 2i - 1 (x) and 2i (y).
"""
import matplotlib.pyplot as plt
import numpy as np

import plot_style

# Input values: two bars pinned to a wall, with a load on the node that joins them
E = 70e3  # elastic modulus [MPa]
BC = np.array([[1, 2, 5, 6], [0, 0, 0, 0]])  # [degrees of freedom], [applied displacements]
F = np.array([0, 0, 0, -1000, 0, 0])  # force on each degree of freedom [N]
CON = np.array([[1, 2], [3, 2]])  # nodes joined by each element
NODE_POS = np.array([[0, 0], [125, 100], [0, 100]])  # position of each node [mm]
AREA = np.array([10, 10])  # cross-sectional area of each element [mm^2]


def element_geometry(connectivity, node_positions, i):
    """Degrees of freedom, length and direction cosines of element i."""
    node1, node2 = connectivity[i] - 1
    dx, dy = node_positions[node2] - node_positions[node1]
    length = np.hypot(dx, dy)
    dof_indices = np.array([2 * node1, 2 * node1 + 1, 2 * node2, 2 * node2 + 1])
    return dof_indices, length, dx / length, dy / length


def calc_strain(connectivity, node_positions, displacements):
    strain = np.zeros(len(connectivity))
    for i in range(len(connectivity)):
        dof, length, cos, sin = element_geometry(connectivity, node_positions, i)
        strain[i] = np.array([-cos, -sin, cos, sin]) @ displacements[dof] / length
    return strain


def assemble_stiffness(E_modulus, connectivity, node_positions, areas):
    total_dof = 2 * len(node_positions)
    K = np.zeros((total_dof, total_dof))
    for i in range(len(connectivity)):
        dof, length, cos, sin = element_geometry(connectivity, node_positions, i)
        # Stiffness along the bar, rotated to the global axes
        local_stiffness = E_modulus * areas[i] / length * np.array([[1, -1], [-1, 1]])
        transformation = np.array([[cos, sin, 0, 0], [0, 0, cos, sin]])
        K[np.ix_(dof, dof)] += transformation.T @ local_stiffness @ transformation
    return K


def calc_ussr(E_modulus, boundary_conditions, external_forces, connectivity, node_positions, areas):
    """Return the displacements, strains, stresses and support reactions."""
    K = assemble_stiffness(E_modulus, connectivity, node_positions, areas)
    fixed = boundary_conditions[0].astype(int) - 1
    free = np.setdiff1d(np.arange(len(K)), fixed)

    displacements = np.zeros(len(K))
    displacements[fixed] = boundary_conditions[1]
    rhs = external_forces[free] - K[np.ix_(free, fixed)] @ displacements[fixed]
    displacements[free] = np.linalg.solve(K[np.ix_(free, free)], rhs)

    strain = calc_strain(connectivity, node_positions, displacements)
    reactions = K @ displacements - external_forces
    return displacements, strain, strain * E_modulus, reactions


def main():
    u, strain, stress, reactions = calc_ussr(E, BC, F, CON, NODE_POS, AREA)
    for el in range(len(CON)):
        print(f"Stress in element {el + 1}: {stress[el]:.2f} MPa")
    for node in range(len(NODE_POS)):
        print(f"Node {node + 1}: displacement ({u[2 * node]:.3f}, {u[2 * node + 1]:.3f}) mm, "
              f"reaction ({reactions[2 * node]:.0f}, {reactions[2 * node + 1]:.0f}) N")

    scale = 20
    moved = NODE_POS + scale * u.reshape(-1, 2)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for el, (i, j) in enumerate(CON - 1):
        ax.plot(*NODE_POS[[i, j]].T, "--", color=plot_style.GREY, label="Unloaded" if el == 0 else None)
        ax.plot(*moved[[i, j]].T, color=plot_style.ORANGE if stress[el] > 0 else plot_style.BLUE,
                label=f"{'Tension' if stress[el] > 0 else 'Compression'}, {abs(stress[el]):.0f} MPa")
    ax.plot(*NODE_POS[[0, 2]].T, "s", color=plot_style.INK, label="Pinned support")
    ax.annotate("1000 N", xy=moved[1] - [0, 31], ha="center")
    ax.annotate("", xy=moved[1] - [0, 26], xytext=moved[1] - [0, 1],
                arrowprops={"arrowstyle": "->", "color": plot_style.INK, "linewidth": 1.5})
    ax.set(xlabel="x [mm]", ylabel="y [mm]", title=f"Two-bar truss, displacements × {scale}")
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    plot_style.save(fig, "truss.png")


if __name__ == "__main__":
    main()

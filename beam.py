"""Cantilever beam in bending, modelled with Euler-Bernoulli beam elements.

The beam is clamped at x = 0. It carries a distributed load a x + b (upwards) and a
point load P at the free end (downwards). The height is constant or tapers linearly.
Units: SI. Displacement is positive upwards.
"""
import matplotlib.pyplot as plt
import numpy as np

import plot_style

# Material and geometry
E = 210e9  # elastic modulus [Pa]
L = 750e-3  # length [m]
W = 15e-3  # width [m]
H0 = 35e-3  # height at the clamped end [m]
H1 = 20e-3  # height at the free end of the tapered beam [m]

# Loads
A_LOAD = 0.02e6  # slope of the distributed load, a [N/m^2]
B_LOAD = 3.0e3  # distributed load at the clamped end, b [N/m]
P = 500.0  # point load at the free end [N]

# Gauss points and weights on [0, 1]. Three points integrate the tapered stiffness exactly.
GAUSS_S, GAUSS_W = np.polynomial.legendre.leggauss(3)
GAUSS_S, GAUSS_W = (GAUSS_S + 1) / 2, GAUSS_W / 2


def height(x, h_end):
    return H0 + (h_end - H0) * x / L


def second_moment(x, h_end):
    return W * height(x, h_end) ** 3 / 12


def element_stiffness(x1, dx, h_end, section):
    """Stiffness of one element, for three ways to treat the changing height.

    "start":      constant, equal to the height at the start of the element
    "midpoint":   constant, equal to the height in the middle of the element
    "integrated": changes along the element
    """
    s, weights = GAUSS_S, GAUSS_W
    position = {"start": 0 * s, "midpoint": 0 * s + 0.5, "integrated": s}[section]
    I = second_moment(x1 + position * dx, h_end)
    # Second derivatives of the shape functions
    B = np.array([12 * s - 6, dx * (6 * s - 4), 6 - 12 * s, dx * (6 * s - 2)]) / dx ** 2
    return E * dx * (B * weights * I) @ B.T


def element_load(x1, dx):
    """Forces and moments on the nodes: the distributed load weighted with the shape functions."""
    q1, q2 = A_LOAD * x1 + B_LOAD, A_LOAD * (x1 + dx) + B_LOAD
    return dx / 60 * np.array([21 * q1 + 9 * q2, (3 * q1 + 2 * q2) * dx,
                               9 * q1 + 21 * q2, -(2 * q1 + 3 * q2) * dx])


def compute_beam(num_elements, h_end=H0, section="integrated"):
    """Return the deflection, rotation and bending moment at the nodes."""
    dx = L / num_elements
    x_start = np.arange(num_elements) * dx
    n = 2 * num_elements + 2  # displacement and rotation at each node
    K, f = np.zeros((n, n)), np.zeros(n)
    k_elements = [element_stiffness(x1, dx, h_end, section) for x1 in x_start]
    f_elements = [element_load(x1, dx) for x1 in x_start]
    for i in range(num_elements):
        dof = slice(2 * i, 2 * i + 4)
        K[dof, dof] += k_elements[i]
        f[dof] += f_elements[i]
    f[-2] -= P

    # The first two degrees of freedom are clamped
    d = np.zeros(n)
    d[2:] = np.linalg.solve(K[2:, 2:], f[2:])

    # Bending moment from the equilibrium of each element
    moment = np.zeros(num_elements + 1)
    for i in range(num_elements):
        moment[i] = -(k_elements[i] @ d[2 * i:2 * i + 4] - f_elements[i])[1]
    return d[0::2], d[1::2], moment


def bending_stress(moment, x, h_end=H0):
    """Largest tensile stress in the cross-section at x."""
    return np.abs(moment) * height(x, h_end) / 2 / second_moment(x, h_end)


def exact_moment(x):
    """Bending moment from the equilibrium of the part of the beam beyond x."""
    r = L - x
    return (A_LOAD * x + B_LOAD) * r ** 2 / 2 + A_LOAD * r ** 3 / 3 - P * r


def exact_tip_deflection(h_end=H0):
    """Unit load method, integrated along the beam with 40 Gauss points."""
    s, weights = np.polynomial.legendre.leggauss(40)
    x = L * (s + 1) / 2
    return L / 2 * np.sum(weights * exact_moment(x) * (L - x) / (E * second_moment(x, h_end)))


def main():
    x = np.linspace(0, L, 11)
    results = {}
    for name, h_end in (("Constant height", H0), ("Tapered", H1)):
        v, _, moment = results[name] = compute_beam(10, h_end)
        stress = bending_stress(moment, x, h_end)
        print(f"{name}: tip deflection {v[-1] * 1e3:.2f} mm (exact: {exact_tip_deflection(h_end) * 1e3:.2f} mm), "
              f"moment at the clamp {moment[0]:.0f} Nm, largest stress {stress.max() / 1e6:.0f} MPa")

    # Deflection and stress along the beam
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for (name, (v, _, moment)), h_end, color in zip(results.items(), (H0, H1), (plot_style.BLUE, plot_style.ORANGE)):
        ax1.plot(x * 1e3, v * 1e3, "o-", color=color, label=name)
        ax2.plot(x * 1e3, bending_stress(moment, x, h_end) / 1e6, "o-", color=color, label=name)
    ax1.set(xlabel="Position along the beam [mm]", ylabel="Deflection [mm]", title="Deflection")
    ax2.set(xlabel="Position along the beam [mm]", ylabel="Stress [MPa]", title="Largest tensile stress")
    ax1.legend()
    ax2.legend()
    plot_style.save(fig, "beam.png")

    # Convergence of the tip deflection of the tapered beam
    elements = np.array([1, 2, 4, 8, 16, 32])
    exact = exact_tip_deflection(H1)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for section, label, order, color in (("start", "Height at the start", 1, plot_style.BLUE),
                                         ("midpoint", "Height in the middle", 2, plot_style.ORANGE),
                                         ("integrated", "Changing height", 4, plot_style.AQUA)):
        error = np.array([abs(compute_beam(i, H1, section)[0][-1] / exact - 1) for i in elements])
        rates = np.log2(error[:-1] / error[1:])
        print(f"{label}: " + ", ".join(f"{e:.1e}" for e in error) + f" (order {rates[-1]:.2f})")
        ax.loglog(elements, error, "o-", color=color, label=f"{label} (order {order})")
    plot_style.element_ticks(ax, elements)
    ax.set(ylabel="Relative error of the tip deflection", title="Tapered beam: three ways to model an element")
    ax.legend()
    plot_style.save(fig, "beam_convergence.png")


if __name__ == "__main__":
    main()

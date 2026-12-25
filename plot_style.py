"""Shared look of the figures."""
import os

import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GREY = "#191919", "#8a8a8a"
FIGURES = os.path.join(os.path.dirname(os.path.realpath(__file__)), "figures")

plt.rcParams.update({
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#e6e6e6",
    "lines.linewidth": 2,
    "lines.markersize": 7,
    "legend.frameon": False,
})


def reference_slope(ax, elements, last_error, order):
    """Dotted line falling with the given order, just below the last point of a curve."""
    elements = np.asarray(elements, dtype=float)
    ax.plot(elements, 0.5 * last_error * (elements / elements[-1]) ** -order, ":", color=GREY,
            label=f"Order {order}")


def element_ticks(ax, elements):
    ax.set_xlabel("Number of elements")
    ax.set_xticks(elements, [str(i) for i in elements])
    ax.minorticks_off()


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, name), dpi=150)
    plt.close(fig)

# Finite element models of bars, trusses and beams

Four small finite element solvers written from scratch in Python with NumPy, from a bar in tension to a tapered beam in bending. Each one is compared with an exact solution or with equilibrium by hand.

I wrote them for the course Linear Modeling (incl. F.E.M.) of the MSc in Aerospace Engineering at TU Delft (2024), and improved them in December 2026.

![Error of the tip deflection of a tapered beam, for three ways to model an element](figures/beam_convergence.png)

*A tapered beam, with three ways to treat its changing height. Letting the height change inside each element is more accurate with 1 element than using the middle height with 8.*

## Results

| Model | Elements | Compared with | Result |
|---|---|---|---|
| `tapered_bar.py` | Linear bar, 2 nodes | Exact displacement | 0.3% error with 4 elements, order 2 |
| `truss.py` | Bar in 2D | Equilibrium by hand | Same forces and reactions |
| `quadratic_bar.py` | Quadratic bar, 3 nodes | Exact displacement | RMS error of 0.0002 mm on 0.84 mm with 4 elements, order 3 |
| `beam.py`, constant height | Euler-Bernoulli beam | Exact deflection and moment | Exact at the nodes, even with 1 element |
| `beam.py`, tapered | Euler-Bernoulli beam | Exact tip deflection | 0.008% error with 4 elements, order 4 |

"Order 2" means that twice as many elements give an error 4 times smaller. Order 3 gives 8 times, and order 4 gives 16 times.

### Tapered bar

An aluminium bar, 250 mm long, narrows from 50 to 25 mm and is pulled with 1 kN. Each element has a constant section, equal to the average over its length.

![Displacement and convergence of the tapered bar](figures/tapered_bar.png)

### Truss

Two bars pinned to a wall carry 1 kN. The solver takes any plane truss: node positions, connections, areas, loads and support displacements.

<img src="figures/truss.png" alt="Truss before and after loading" width="600">

### Quadratic bar

A bar with an axial load that grows along its length. The exact displacement is a cubic, so a quadratic element comes close but does not match it between the nodes.

![Displacement and convergence of the quadratic bar](figures/quadratic_bar.png)

### Beam

A steel cantilever, 750 mm long, with a distributed load upwards and a point load downwards at the free end. The height is either constant (35 mm) or tapers to 20 mm.

| | Constant height | Tapered |
|---|---|---|
| Tip deflection | 42.95 mm | 58.86 mm |
| Bending moment at the clamp | 3281 Nm | 3281 Nm |
| Largest tensile stress | 1071 MPa | 1071 MPa |

![Deflection and stress along the beam](figures/beam.png)

## Run it

```bash
pip install -r requirements.txt
python beam.py     # each script runs on its own and saves its figures in figures/
pytest             # compares all models with the exact solutions
```

The input values are at the top of each script. The tests also run on GitHub after every push.

## Limitations

- The models are linear: small displacements and elastic material. The beam's stress of 1071 MPa is above the yield strength of most steels, so a real beam with this load would probably bend permanently.
- The beam model leaves out shear deformation, which is small for a beam this slender.
- The truss model does not check buckling of the bars in compression.

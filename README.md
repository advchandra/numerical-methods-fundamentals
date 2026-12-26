# Numerical methods: the building blocks

These are short codes for the methods that the flow solvers in `cough-euler-lagrange-dns` and `incompressible-dns-validation` are built from:
- root finding for nonlinear equations;
- diffusion and convection–diffusion on finite-volume grids;
- tridiagonal and iterative matrix solvers, on the CPU and the GPU;
- the projection step that makes a velocity field divergence free.

Most codes check themselves at the end, against an exact solution or a known root. The results below are from runs of the files as they are here. Three of the comparison plots are shown below, as the codes make them.

| Code | What it solves | Check | Result |
|---|---|---|---|
| `Newton_Raphson.py` | x³ − 2x² − 11x + 12 = 0 | exact root 4, order of convergence | root 4.0; order 1.93, 2.00, 2.01 |
| `secant_method.py` | x³ − x − 1 = 0 | root from `numpy.roots`, order of convergence | root 1.3247180; order about 1.6 |
| `fixed_point_iteration.py` | three coupled quadratic equations | residual | (4.543, 5.129, 3.742); residual 4e-15 |
| `bisection_matrix.py` | x − y − 4 = 0, x + y² − 9 = 0 | exact root | (1.2087, −2.7913); error 3e-13 |
| `nonlinear_ode.py` | du/dx + u² = 0, u(0) = 1 | exact 1/(1 + x) | mean error 0.29 % |
| `transient_1D_diffusion_validated.py` | 1D transient conduction in a slab | exact series solution | error 2.3e-7 down to 1.5e-8 |
| `steady_2D_diffusion_validated.py` | 2D steady conduction in a plate | exact series solution | error norm 0.024 on a 20 × 30 grid |
| `diffusion_1D_cuda.py` | 1D diffusion to steady state on the GPU | exact linear profile | error variance 6e-25 |
| `convection_diffusion_1D_schemes.py` | 1D steady convection–diffusion, four schemes | exact exponential profile | rms error at Pe = 150: upwind 0.051, central 0.31, van Leer 0.029, exponential 4e-15 |
| `convection_diffusion_3D.py` | implicit 3D momentum step on the staggered grid | – | – |
| `Thomas_algorithm.py` | tridiagonal system, 1.5 million rows | A·x gives back the right side | 0.8 s |
| `Thomas_algorithm_cuda.py` | the same on the GPU | max \|A·x − b\| | 4e-16 |
| `red_black_diffusion.py` | 3D Poisson equation, 501³ points, on the GPU | – | 1000 iterations in 33 s |
| `projection_cds_1D_sor.py` | 1D projection, pressure by SOR | projected velocity must be u = 1 | max \|u − 1\| = 2.6e-11 |
| `2D_pressure_projection_new.py` | 2D projection in a channel | divergence after the projection | max 3e-14 per cell |
| `cough_mpi_latest.py` | the cough flow solver on six CPU processes with MPI | divergence after the projection | 0.019 before, 6e-12 after |

## Nonlinear equations

### `Newton_Raphson.py`
Newton–Raphson on a cubic with roots −3, 1 and 4, starting from x = 5. At the end the error is taken against the exact root 4, and the order of convergence p = ln(e₍ₙ₊₁₎/eₙ)/ln(eₙ/e₍ₙ₋₁₎) is printed. Newton–Raphson should give p = 2: the number of correct digits doubles each step.

### `secant_method.py`
The secant method on x³ − x − 1 = 0. It needs no derivative, only the last two guesses. Its order should be (1 + √5)/2 ≈ 1.618. The check prints about 1.6, until round-off is reached.

### `fixed_point_iteration.py`
Fixed-point iteration for three coupled quadratic equations, written as x = g(x): each equation is solved for its own unknown by a square root. It runs 55 iterations. The residual of all three equations at the end is 4e-15.

### `bisection_matrix.py`
Bisection for a system of two equations, by nested bisection:
- the outer bisection is on y, between two values where equation 2 changes sign;
- for every y tried, an inner bisection on x solves equation 1.

It finds the root (1.2087, −2.7913) to 3e-13. Eliminating x from the two equations gives y² + y − 5 = 0, which is the check. An earlier version, which bisected along a straight line between two points, is kept at the end of the file as a comment. It does not reach the root, because the root is not on that line.

### `nonlinear_ode.py`
The nonlinear equation du/dx + u² = 0 with u(0) = 1, discretised on 40 points. The linear test du/dx = u is solved first with a sparse direct solver. The nonlinear problem is then solved by Richardson iteration. The exact solution is u = 1/(1 + x).

![nonlinear ODE against the exact solution](figures/nonlinear_ode.png)

## Diffusion and convection–diffusion

### `transient_1D_diffusion_validated.py`
A slab at T = 0.1, with both faces raised to T = 1 at t = 0. Finite volume with 50 cells, implicit Euler in time, run until the profile stops changing. Every 500 steps the result is compared with the exact series solution.

### `steady_2D_diffusion_validated.py`
Steady conduction in a 1.0 × 1.5 plate, with T = 2 on one side and T = 1 on the other three. Finite volume on a 20 × 30 grid, solved directly. The temperature along one line is compared with the exact series solution.

![2D conduction against the exact solution](figures/steady_2D_diffusion.png)

### `diffusion_1D_cuda.py`
1D diffusion between two fixed values, stepped in time to steady state by a Numba CUDA kernel (one thread per point). The steady profile must be the straight line between the two values.

### `convection_diffusion_1D_schemes.py`
Steady 1D convection–diffusion, φ fixed at both ends, at a Peclet number of 150. Four ways of writing the convective flux at the cell faces:
- first-order upwind;
- central differences;
- the exponential scheme, which uses the exact solution between two nodes;
- van Leer limited; the limiter depends on the solution, so the system is solved again until the change is below 1e-12.

Each is compared with the exact exponential profile. At this Peclet number:
- central differences oscillate (rms error 0.31);
- upwind smears the layer at the outlet (0.051);
- van Leer is the closest of the three (0.029);
- the exponential scheme is exact to round-off.

![four convection schemes against the exact profile](figures/convection_diffusion_1D.png)

The code ends with `plt.show()`, so it waits until the plot window is closed.

### `convection_diffusion_3D.py`
One implicit momentum step for u, v and w on the staggered 3D grid of the flow solvers, 25 cells per side. The matrix is solved by a Jacobi iteration written out by hand, without a library solver. It runs 20 time steps and prints the change per step.

## Matrix solvers

### `Thomas_algorithm.py` and `Thomas_algorithm_cuda.py`
The Thomas algorithm for a tridiagonal system of 1.5 million rows:
- a forward sweep removes the lower diagonal;
- back substitution then gives x.

The check multiplies the matrix with x and compares the product with the right side.
- **CPU (Numba):** 0.8 s.
- **GPU:** one thread walks the whole line, because every row needs the row before it. This makes it slower than the CPU here (18 s). In a 3D solver every grid line is its own system and gets its own thread, which is where the GPU version pays off.

### `red_black_diffusion.py`
The 3D Poisson equation with a point source at the centre of a 501³ grid, solved by red–black SOR (ω = 1.85) on the GPU in single precision. The points are coloured like a chess board. All points of one colour depend only on the other colour, so each colour can be updated in parallel. This is the pressure solver of the cough DNS in its simplest form. 1000 iterations take 33 s on an RTX A4000.

## The projection step

The flow solvers make the velocity divergence free by a projection:
1. compute the divergence of the velocity in every cell, as the net flux through its faces;
2. solve a Poisson equation for the pressure, with the divergence on the right side;
3. subtract the pressure gradient from the face velocities.

The two codes below do only this step, so that it can be checked on its own. The full 2D and 3D solvers that use it are in `incompressible-dns-validation`.

### `projection_cds_1D_sor.py`
1D, second-order central differences on a staggered grid, with the pressure solved by SOR. The face velocities start random, with u = 1 at both ends. The only divergence-free field with these end values is u = 1, so that is what the projection must give.
- The divergence drops from 42 to 1e-9 after 249 SOR sweeps.
- max |u − 1| = 2.6e-11.

### `2D_pressure_projection_new.py`
A 2D channel with 25 × 20 cells, inflow u = 1 on the left and an open outlet. The code takes one implicit diffusion step and then one projection:
- The Poisson matrix is built from the face connections of every cell. A cell next to a wall drops the neighbour on that side.
- The pressure at the outlet is pinned to zero.
- After the projection the divergence is below 3e-14 in every cell.

## Parallel solver

### `cough_mpi_latest.py`
The cough flow solver on several CPU processes with MPI (`mpi4py`), on a coarse 82 × 26 × 26 grid:
- the unknowns are split into equal blocks, one per process;
- each process solves the momentum equations for its block; the blocks are gathered and the full field is sent back to every process;
- the pressure is solved by Jacobi iteration, to a change below 1e-12; the processes add up the change with `allreduce`.

The number of processes must divide the 82 × 27 × 27 = 59778 pressure unknowns, so it is run on six:

```
mpirun -n 6 python cough_mpi_latest.py
```

The first two steps:

| Step | Divergence before the projection | Jacobi iterations | Divergence after the projection |
|---|---|---|---|
| 1 | 0.0192 | 5409 | 5.9e-12 |
| 2 | 0.0192 | 1637 | 5.9e-12 |

The divergence is the L2 norm over all cells. The second step needs fewer iterations because it starts from the pressure of the first. On six cores the first step took 1.5 minutes and the second half a minute.

The production DNS later moved to one GPU (`cough-euler-lagrange-dns`).

## Running

Each code runs on its own:

```
python Newton_Raphson.py
```

## Requirements

- Python 3 with NumPy, SciPy, Matplotlib and Numba.
- For the GPU codes: CuPy and an NVIDIA GPU with CUDA.
- For `cough_mpi_latest.py`: mpi4py and an MPI library.

## License

MIT, see `LICENSE`.

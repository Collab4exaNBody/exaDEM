# Brownian motion in a bounding ball

This example shows the `brownian_force` operator (Langevin thermostat): about 155 spheres of radius 0.25 are confined in a fixed ball of radius 6 and diffuse under a Stokes drag and a thermal random force.

For each particle, at each time step:

```
F += -6 pi eta a_h v   + sqrt(2 kT 6 pi eta a_h / dt)   psi
M += -8 pi eta a_h^3 w + sqrt(2 kT 8 pi eta a_h^3 / dt) phi
```

with `a_h = hydro_factor * radius` and `psi`, `phi` vectors of independent standard Gaussian numbers. The random numbers come from a hash of (seed, particle id, timestep), so a run is reproducible and does not depend on the MPI decomposition.

## Parameters (reduced units)

| Quantity | Value |
|---|---|
| radius `a`, density | 0.25, 1 |
| viscosity `eta`, `kT` | 10, 1 |
| velocity relaxation time `tau_I = m / (6 pi eta a)` | 1.4e-3 |
| diffusion coefficient `D = kT / (6 pi eta a)` | 0.021 |
| contact stiffness `kn`, time step `dt` | 4e4, 1e-4 |

The time step must stay well below `tau_I` and the contact time `sqrt(m/kn)`.

## Command

```
mpirun -n 1 ../../exaDEM brownien_sphere_englobante.msp --omp_num_threads 4
```

## Expected results

- Kinetic energy per particle in the log: about 1.5 (= 3/2 kT, equipartition).
- "Rotation energy" per particle in the log: about 60. exaDEM prints 1/2 m w^2, so the expected value is 3/2 kT x m/I = 1.5 / (0.4 a^2).
- In Paraview, the particle trajectories (Temporal Particles To Pathlines filter) show a random walk inside the ball.
- For less agitation, set `kT: 0.1` (the diffusion coefficient is divided by 10).

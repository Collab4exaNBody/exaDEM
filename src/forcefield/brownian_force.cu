/*
Licensed to the Apache Software Foundation (ASF) under one
or more contributor license agreements.  See the NOTICE file
distributed with this work for additional information
regarding copyright ownership.  The ASF licenses this file
to you under the Apache License, Version 2.0 (the
"License"); you may not use this file except in compliance
with the License.  You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.
*/

// onika
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

// exanb
#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/core/parallel_grid_algorithm.h>
#include <mpi.h>

// exaDEM
#include <exaDEM/forcefield/brownian_force.hpp>
#include <exaDEM/traversal.hpp>

namespace exaDEM {
using namespace exanb;

template <typename GridT,
          class = AssertGridHasFields<GridT, field::_id, field::_radius, field::_vx, field::_vy, field::_vz,
                                      field::_fx, field::_fy, field::_fz, field::_vrot, field::_mom>>
class BrownianForce : public OperatorNode {
  using ComputeFields = field_accessor_tuple_from_field_set_t<
      FieldSet<field::_id, field::_radius, field::_vx, field::_vy, field::_vz, field::_fx, field::_fy, field::_fz,
               field::_vrot, field::_mom>>;
  static constexpr ComputeFields compute_field_set{};

  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(GridT, grid, INPUT_OUTPUT, REQUIRED);
  ADD_SLOT(Traversal, traversal_real, INPUT, REQUIRED, DocString{"list of non empty cells within the current grid"});
  // slots globaux : connectés automatiquement par leur nom
  ADD_SLOT(double, dt, INPUT, REQUIRED, DocString{"time step"});
  ADD_SLOT(long, timestep, INPUT, REQUIRED, DocString{"iteration number"});
  // paramètres lus dans le .msp
  ADD_SLOT(double, kT, INPUT, REQUIRED, DocString{"thermal energy k_B T"});
  ADD_SLOT(double, viscosity, INPUT, REQUIRED, DocString{"fluid viscosity eta"});
  ADD_SLOT(long, seed, INPUT, 12345, DocString{"random seed"});
  ADD_SLOT(double, hydro_factor, INPUT, 1.0,
           DocString{"hydrodynamic radius = hydro_factor * radius (radius = bounding sphere for polyhedra)"});

 public:
  inline std::string documentation() const final {
    return R"EOF(
        Brownian motion (Langevin thermostat): Stokes drag + random force (fluctuation-dissipation).
          F += -6 pi eta a_h v      + sqrt(2 kT 6 pi eta a_h / dt) psi
          T += -8 pi eta a_h^3 w    + sqrt(2 kT 8 pi eta a_h^3 / dt) phi
        with a_h = hydro_factor * radius (radius = bounding sphere for polyhedra).
        Random numbers = hash(seed, particle id, timestep): independent of MPI decomposition.
        Requires dt << m / (6 pi eta a_h).

        YAML example:

          compute_force:
            - brownian_force:
               kT: 4.05e-21          # thermal energy k_B T [J]
               viscosity: 1.0e-3     # fluid viscosity eta [Pa.s]
               hydro_factor: 1.0     # optional, default 1.0
               seed: 2026            # optional, default 12345
        )EOF";
  }

inline void execute() final {    
  const double h = *hydro_factor;                                                 
  BrownianForceFunctor funcP{6.0 * M_PI * (*viscosity)*h,                           
                             2.0 * (*kT) / (*dt),
                             static_cast<uint64_t>(*seed),
                             static_cast<uint64_t>(*timestep),
                             8.0 * M_PI * (*viscosity) * h * h * h};
  const ComputeCellParticlesOptions ccpo =                                        
      traversal_real->get_compute_cell_particles_options();
  compute_cell_particles(*grid, false, funcP, compute_field_set,                  
                         parallel_execution_context(), ccpo);
}
};

// === register factories ===
ONIKA_AUTORUN_INIT(brownian_force) {
  OperatorNodeFactory::instance()->register_factory("brownian_force", make_grid_variant_operator<BrownianForce>);
}

}  // namespace exaDEM

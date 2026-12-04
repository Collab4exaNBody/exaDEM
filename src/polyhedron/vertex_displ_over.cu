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

#include <onika/math/basic_types.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

// exanb
#include <exanb/core/domain.h>
#include <exanb/core/grid.h>
#include <exanb/core/grid_fields.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/core/parallel_grid_algorithm.h>
#include <exanb/mpi/particle_displ_over_async_request.h>

// reduce
#include <exanb/compute/reduce_cell_particles.h>
#include <mpi.h>

#include <algorithm>

// exaDEM
#include <exaDEM/polyhedron/backup_dem.hpp>
#include <exaDEM/shapes.hpp>
#include <exaDEM/traversal.hpp>

namespace exaDEM {
using namespace exanb;
template <typename GridT>
class VertexDisplacementOver : public OperatorNode {
  static constexpr FieldSet<field::_rx, field::_ry, field::_rz, field::_type, field::_homothety, field::_orient>
      reduce_field_set{};
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(GridT, grid, INPUT, REQUIRED);
  ADD_SLOT(double, threshold, INPUT, 0.0, DocString{"Half of the neighbor list skin (rcut_inc / 2), in lab space"});
  ADD_SLOT(double, rcut_max, INPUT, REQUIRED, DocString{"Maximum center-to-center contact distance, in lab space"});
  ADD_SLOT(Domain, domain, INPUT);
  ADD_SLOT(bool, async, INPUT, false);
  ADD_SLOT(shapes, shapes_collection, INPUT, REQUIRED, DocString{"Collection of shapes"});
  ADD_SLOT(bool, result, OUTPUT);
  ADD_SLOT(DEMBackupData, backup_dem, INPUT, REQUIRED);
  ADD_SLOT(Traversal, traversal_real, INPUT, REQUIRED, DocString{"list of non empty cells within the current grid"});
  ADD_SLOT(ParticleDisplOverAsyncRequest, particle_displ_comm, INPUT_OUTPUT);

 public:
  // -----------------------------------------------
  // -----------------------------------------------
  inline std::string documentation() const final {
    return R"EOF(
        This operator computes the non-affine displacement of each vertex since the backup_dem backup and sets result
        to true if at least one vertex has moved further than threshold - 0.5 * ||F - I|| * (rcut_max + 2 * threshold),
        F being the deformation gradient of the box since the backup. The box deformation is thus accounted for through
        the neighbor distance rather than the absolute position, which makes the criterion independent of the box size.

        YAML example:

          - vertex_displ_over
  )EOF";
  }

  // -----------------------------------------------
  // -----------------------------------------------
  inline void execute() final {
    MPI_Comm comm = *mpi;
    shapes& shps = *shapes_collection;

    // interest for auto here, is to be able to easily switch between single and double precision floats if needed.
    const double strain = box_strain_since_backup(backup_dem->xform_, domain->xform());
    const double max_dist = std::max(0.0, *threshold - 0.5 * strain * (*rcut_max + 2.0 * (*threshold)));
    const double max_dist2 = max_dist * max_dist;
    ldbg << "vertex_displ_over: box strain = " << strain << ", threshold = " << max_dist << std::endl;

    const ReduceCellParticlesOptions rcpo = traversal_real->get_reduce_cell_particles_options();

    const bool defbox = !domain->xform_is_identity();

    particle_displ_comm->m_comm = *mpi;
    particle_displ_comm->m_request = MPI_REQUEST_NULL;
    particle_displ_comm->m_particles_over = 0;
    particle_displ_comm->m_all_particles_over = 0;
    particle_displ_comm->m_async_request = false;
    particle_displ_comm->m_request_started = false;

    if (*async) {
      ldbg << "Async particle_displ_over => result set to false" << std::endl;
      particle_displ_comm->m_async_request = true;
      auto user_cb = onika::parallel::ParallelExecutionCallback{reduction_end_callback, &(*particle_displ_comm)};

      if (defbox) {
        ReduceMaxVertexDisplacementFunctor<true> func = {backup_dem->view(), max_dist2, shps.view(), domain->xform()};

        reduce_cell_particles(*grid, false, func, particle_displ_comm->m_particles_over, reduce_field_set,
                              parallel_execution_context(), user_cb, rcpo);
      } else {  // defbox
        ReduceMaxVertexDisplacementFunctor<false> func = {backup_dem->view(), max_dist2, shps.view(), domain->xform()};

        reduce_cell_particles(*grid, false, func, particle_displ_comm->m_particles_over, reduce_field_set,
                              parallel_execution_context(), user_cb, rcpo);
      }
      particle_displ_comm->start_mpi_async_request();
      *result = false;
    } else {  // async
      ldbg << "Nb part moved over " << max_dist << " (local) = " << particle_displ_comm->m_particles_over << std::endl;
      if (grid->number_of_cells() > 0) {
        auto user_cb = onika::parallel::ParallelExecutionCallback{};
        if (defbox) {
          ReduceMaxVertexDisplacementFunctor<true> func = {backup_dem->view(), max_dist2, shps.view(), domain->xform()};

          reduce_cell_particles(*grid, false, func, particle_displ_comm->m_particles_over, reduce_field_set,
                                parallel_execution_context(), user_cb, rcpo);
        } else {  // defbox
          ReduceMaxVertexDisplacementFunctor<false> func = {backup_dem->view(), max_dist2, shps.view(),
                                                            domain->xform()};

          reduce_cell_particles(*grid, false, func, particle_displ_comm->m_particles_over, reduce_field_set,
                                parallel_execution_context(), user_cb, rcpo);
        }
      }
      MPI_Allreduce(&(particle_displ_comm->m_particles_over), &(particle_displ_comm->m_all_particles_over), 1,
                    MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm);
      ldbg << "Nb part moved over " << max_dist << " (local/all) = " << particle_displ_comm->m_particles_over << " / "
           << particle_displ_comm->m_all_particles_over << std::endl;
      *result = (particle_displ_comm->m_all_particles_over > 0);
    }
  }

  static inline void reduction_end_callback(void* userData) {
    ::exanb::ldbg << "async CPU/GPU reduction done, start async MPI collective" << std::endl;
    auto* particle_displ_comm = static_cast<ParticleDisplOverAsyncRequest*>(userData);
    assert(particle_displ_comm != nullptr);
    assert(particle_displ_comm->m_all_particles_over >= particle_displ_comm->m_particles_over);
    particle_displ_comm->start_mpi_async_request();
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(vertex_displ_over) {
  OperatorNodeFactory::instance()->register_factory("vertex_displ_over",
                                                    make_grid_variant_operator<VertexDisplacementOver>);
}
}  // namespace exaDEM

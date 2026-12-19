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
#include <mpi.h>
#include <type_traits>

#include <onika/scg/operator.h>
#include <onika/scg/operator_slot.h>
#include <onika/scg/operator_factory.h>
#include <onika/log.h>

#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>

#include <exaDEM/annular/annular_boundary.hpp>

namespace exaDEM {
using namespace exanb;

template <typename GridT, class = AssertGridHasFields<GridT, field::_rx, field::_ry, field::_rz, field::_vx, field::_vy,
                                                      field::_vz, field::_fx, field::_fy, field::_fz, field::_id,
                                                      field::_orient, field::_vrot, field::_mom>>
class AnnularGhostUpdateNode : public OperatorNode {
  using ParticleTuple = typename GridT::CellParticles::TupleValueType;
  static_assert(std::is_trivially_copyable_v<ParticleTuple>);

  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(long, mpi_tag, INPUT, 220194);
  ADD_SLOT(GridT, grid, INPUT_OUTPUT, REQUIRED);
  ADD_SLOT(AnnularGhostCommScheme, annular_ghost_comm_scheme, INPUT, REQUIRED);
  ADD_SLOT(bool, create_particles, INPUT, false, DocString{"create the ghost particles (after a migration)"});

  std::vector<std::vector<ParticleTuple>> m_send;
  std::vector<std::vector<ParticleTuple>> m_recv;

 public:
  inline std::string documentation() const final {
    return R"EOF(
Sends the rotated copies of the particles close to the `angle` edge of the annular sector into the ghost cells
below the domain y-min. All the particle fields are sent: positions, velocities, orientations, angular velocities
are rotated; forces and moments of the ghosts are set to zero (they receive the seam contact forces, sent back by
annular_ghost_forces). Ghost ids are marked so that the seam pairs are kept by the neighbor search.

YAML example:

  update_particles_fast_body:
    - ghost_update_rq
    - annular_ghost_update
    - compute_fast_vertices
)EOF";
  }

  inline void execute() final {
    MPI_Comm comm = *mpi;
    int nprocs = 1;
    MPI_Comm_size(comm, &nprocs);

    const AnnularGhostCommScheme& scheme = *annular_ghost_comm_scheme;
    if (int(scheme.partners.size()) != nprocs) {
      fatal_error() << "annular_ghost_update: the annular ghost communication scheme is not built" << std::endl;
    }
    auto& g = *grid;
    auto* cells = g.cells();
    const AnnularBoundary& bc = scheme.bc;
    const AnnularBoundary::Rotation R(-bc.angle);

    m_send.resize(nprocs);
    m_recv.resize(nprocs);
    for (int q = 0; q < nprocs; q++) {
      m_send[q].resize(scheme.partners[q].send.size());
      m_recv[q].resize(scheme.partners[q].n_recv());
    }

#pragma omp parallel
    for (int q = 0; q < nprocs; q++) {
      const auto& send = scheme.partners[q].send;
#pragma omp for schedule(static) nowait
      for (size_t k = 0; k < send.size(); k++) {
        ParticleTuple tp = cells[send[k].cell][send[k].p];
        annular_transform_tuple(tp, bc, R, send[k].zshift * scheme.lz);
        tp[field::id] |= kAnnularGhostIdBit;
        tp[field::fx] = 0;
        tp[field::fy] = 0;
        tp[field::fz] = 0;
        tp[field::mom] = Vec3d{0, 0, 0};
        m_send[q][k] = tp;
      }
    }

    annular_exchange(comm, *mpi_tag, m_send, m_recv);

    if (*create_particles) {
      for (const auto& [c, n] : scheme.ghost_cells) {
        if (!cells[c].empty()) {
          fatal_error() << "annular_ghost_update: ghost cell " << c << " is not empty before the annular ghosts"
                        << std::endl;
        }
        cells[c].resize(n, g.cell_allocator());
      }
    }

#pragma omp parallel
    for (int q = 0; q < nprocs; q++) {
      const auto& P = scheme.partners[q];
#pragma omp for schedule(dynamic) nowait
      for (size_t h = 0; h < P.recv_cell.size(); h++) {
        auto& cell = cells[P.recv_cell[h]];
        assert(P.recv_offset[h] + P.recv_first[h + 1] - P.recv_first[h] <= cell.size());
        for (size_t j = P.recv_first[h]; j < P.recv_first[h + 1]; j++) {
          cell.set_tuple(P.recv_offset[h] + j - P.recv_first[h], m_recv[q][j]);
        }
      }
    }

    if (*create_particles) {
      g.rebuild_particle_offsets();
    }
  }
};

ONIKA_AUTORUN_INIT(annular_ghost_update) {
  OperatorNodeFactory::instance()->register_factory("annular_ghost_update",
                                                    make_grid_variant_operator<AnnularGhostUpdateNode>);
}
}  // namespace exaDEM

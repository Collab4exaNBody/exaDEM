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

#include <onika/scg/operator.h>
#include <onika/scg/operator_slot.h>
#include <onika/scg/operator_factory.h>
#include <onika/log.h>

#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>

#include <exaDEM/annular/annular_boundary.hpp>

namespace exaDEM {
using namespace exanb;

template <typename GridT, class = AssertGridHasFields<GridT, field::_fx, field::_fy, field::_fz, field::_mom>>
class AnnularGhostForcesNode : public OperatorNode {
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(long, mpi_tag, INPUT, 220195);
  ADD_SLOT(GridT, grid, INPUT_OUTPUT, REQUIRED);
  ADD_SLOT(AnnularGhostCommScheme, annular_ghost_comm_scheme, INPUT, REQUIRED);

  struct ForceMoment {
    Vec3d f, m;
  };
  std::vector<std::vector<ForceMoment>> m_send;  // from the ghosts
  std::vector<std::vector<ForceMoment>> m_recv;  // to the owners

 public:
  inline std::string documentation() const final {
    return R"EOF(
Sends the forces and moments accumulated on the annular ghosts (contacts across the sector seam, computed on the
angle 0 side only) back to their owners, rotated by +angle, and resets them on the ghosts.
Must be called after the contact forces and before the forces are used.

YAML example:

  freeze:
    - annular_ghost_forces
    - reine_des_neiges
)EOF";
  }

  inline void execute() final {
    MPI_Comm comm = *mpi;
    int nprocs = 1;
    MPI_Comm_size(comm, &nprocs);

    const AnnularGhostCommScheme& scheme = *annular_ghost_comm_scheme;
    if (int(scheme.partners.size()) != nprocs) {
      fatal_error() << "annular_ghost_forces: the annular ghost communication scheme is not built" << std::endl;
    }
    auto* cells = grid->cells();
    const AnnularBoundary::Rotation R(scheme.bc.angle);

    m_send.resize(nprocs);
    m_recv.resize(nprocs);

    // pack the ghost contributions, in the order they were received
    for (int q = 0; q < nprocs; q++) {
      const auto& P = scheme.partners[q];
      m_send[q].resize(P.n_recv());
      m_recv[q].resize(P.send.size());
      for (size_t h = 0; h < P.recv_cell.size(); h++) {
        auto& cell = cells[P.recv_cell[h]];
        for (size_t k = P.recv_first[h]; k < P.recv_first[h + 1]; k++) {
          const size_t p = P.recv_offset[h] + k - P.recv_first[h];
          m_send[q][k].f = R.vec(Vec3d{cell[field::fx][p], cell[field::fy][p], cell[field::fz][p]});
          m_send[q][k].m = R.vec(cell[field::mom][p]);
          cell[field::fx][p] = 0;
          cell[field::fy][p] = 0;
          cell[field::fz][p] = 0;
          cell[field::mom][p] = Vec3d{0, 0, 0};
        }
      }
    }

    annular_exchange(comm, *mpi_tag, m_send, m_recv);

    // a particle may have several images: accumulate sequentially
    for (int q = 0; q < nprocs; q++) {
      const auto& send = scheme.partners[q].send;
      for (size_t k = 0; k < send.size(); k++) {
        auto& cell = cells[send[k].cell];
        const size_t p = send[k].p;
        cell[field::fx][p] += m_recv[q][k].f.x;
        cell[field::fy][p] += m_recv[q][k].f.y;
        cell[field::fz][p] += m_recv[q][k].f.z;
        cell[field::mom][p] += m_recv[q][k].m;
      }
    }
  }
};

ONIKA_AUTORUN_INIT(annular_ghost_forces) {
  OperatorNodeFactory::instance()->register_factory("annular_ghost_forces",
                                                    make_grid_variant_operator<AnnularGhostForcesNode>);
}
}  // namespace exaDEM

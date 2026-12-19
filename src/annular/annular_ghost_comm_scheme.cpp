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
#include <omp.h>
#include <algorithm>
#include <tuple>
#include <unordered_map>

#include <onika/scg/operator.h>
#include <onika/scg/operator_slot.h>
#include <onika/scg/operator_factory.h>
#include <onika/log.h>
#include <onika/mpi/data_types.h>

#include <exanb/core/grid.h>
#include <exanb/core/domain.h>
#include <exanb/core/grid_algorithm.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/core/particle_id_codec.h>

#include <exaDEM/annular/annular_boundary.hpp>

namespace exaDEM {
using namespace exanb;

template <typename GridT, class = AssertGridHasFields<GridT, field::_rx, field::_ry, field::_rz>>
class AnnularGhostCommSchemeNode : public OperatorNode {
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(long, mpi_tag, INPUT, 220193);
  ADD_SLOT(GridT, grid, INPUT, REQUIRED);
  ADD_SLOT(Domain, domain, INPUT, REQUIRED);
  ADD_SLOT(AnnularBoundary, annular_bc, INPUT, REQUIRED);
  ADD_SLOT(AnnularGhostCommScheme, annular_ghost_comm_scheme, INPUT_OUTPUT);

 public:
  inline std::string documentation() const final {
    return R"EOF(
Builds the communication scheme of the annular ghosts: the particles close to the `angle` edge of the sector are
rotated by -angle and sent to the ranks whose ghost cells (below the domain y-min) contain them.
Must be called after ghost_comm_scheme, at each particle migration.

YAML example:

  ghost_full_update:
    - ghost_comm_scheme
    - ghost_update_all
    - annular_ghost_comm_scheme
    - annular_ghost_update: { create_particles: true }
)EOF";
  }

  inline void execute() final {
    MPI_Comm comm = *mpi;
    const int tag = *mpi_tag;
    int nprocs = 1;
    MPI_Comm_size(comm, &nprocs);

    const AnnularBoundary& bc = *annular_bc;
    const Domain& dom = *domain;
    const std::string err = bc.check(dom);
    if (!err.empty()) {
      fatal_error() << "annular_ghost_comm_scheme: " << err << std::endl;
    }

    const GridT& g = *grid;
    const ssize_t gl = g.ghost_layers();
    const double cs = dom.cell_size();
    const double gw = gl * cs;
    const Vec3d bmin = dom.origin();
    const GridBlock my_block = enlarge_block(g.block(), -gl);

    // ghost blocks of all the ranks
    std::vector<GridBlock> blocks(nprocs);
    MPI_Allgather((char*)&my_block, sizeof(GridBlock), MPI_CHAR, (char*)blocks.data(), sizeof(GridBlock), MPI_CHAR,
                  comm);
    for (auto& b : blocks) {
      b = enlarge_block(b, gl);
    }

    AnnularGhostCommScheme& scheme = *annular_ghost_comm_scheme;
    scheme.bc = bc;
    scheme.lz = dom.bounds_size().z;
    scheme.partners.assign(nprocs, AnnularGhostPartner{});
    scheme.ghost_cells.clear();

    std::vector<int> zshifts = {0};
    if (dom.periodic_boundary_z()) {
      zshifts = {-1, 0, 1};
    }

    const AnnularBoundary::Rotation R(-bc.angle);
    const auto* cells = g.cells();
    const size_t n_cells = g.number_of_cells();

    // per thread, per partner selection
    std::vector<std::vector<std::vector<AnnularGhostItem>>> selected;
    size_t far_beyond = 0;
#pragma omp parallel
    {
#pragma omp single
      selected.assign(omp_get_num_threads(), std::vector<std::vector<AnnularGhostItem>>(nprocs));
      auto& mine = selected[omp_get_thread_num()];
#pragma omp for schedule(dynamic) reduction(+ : far_beyond)
      for (size_t c = 0; c < n_cells; c++) {
        if (g.is_ghost_cell(c)) {
          continue;
        }
        const size_t n = cells[c].size();
        const double* __restrict__ rx = cells[c][field::rx];
        const double* __restrict__ ry = cells[c][field::ry];
        const double* __restrict__ rz = cells[c][field::rz];
        for (size_t p = 0; p < n; p++) {
          const Vec3d r = {rx[p], ry[p], rz[p]};
          if (!bc.above_bisector(r)) {
            continue;
          }
          const Vec3d rr = bc.rotate_point(R, r) - bmin;
          if (rr.y < -gw) {
            continue;
          }
          if (rr.y > gw) {
            ++far_beyond;
          }
          // particles beyond the edge, not yet wrapped, stay in the first ghost layer
          IJK loc = make_ijk(rr / cs);
          loc.j = std::min(loc.j, ssize_t(-1));
          for (int zs : zshifts) {
            const IJK zloc = {loc.i, loc.j, loc.k + zs * dom.grid_dimension().k};
            for (int q = 0; q < nprocs; q++) {
              if (inside_block(blocks[q], zloc)) {
                const uint32_t dst = grid_ijk_to_index(dimension(blocks[q]), zloc - blocks[q].start);
                mine[q].push_back({dst, uint32_t(c), uint32_t(p), int8_t(zs)});
              }
            }
          }
        }
      }
    }
    if (far_beyond > 0) {
      lout << "annular_ghost_comm_scheme: " << far_beyond
           << " particles are far beyond the sector edge, they should have been wrapped (annular_wrap)" << std::endl;
    }

    // merge, sort by destination cell, one header (destination cell, number of particles) per cell
    std::vector<std::vector<uint64_t>> send_header(nprocs), recv_header(nprocs);
    std::vector<size_t> send_count(nprocs, 0), recv_count(nprocs, 0);
    for (int q = 0; q < nprocs; q++) {
      auto& items = scheme.partners[q].send;
      for (auto& t : selected) {
        items.insert(items.end(), t[q].begin(), t[q].end());
      }
      std::sort(items.begin(), items.end(), [](const AnnularGhostItem& a, const AnnularGhostItem& b) {
        return std::tie(a.dst_cell, a.cell, a.p, a.zshift) < std::tie(b.dst_cell, b.cell, b.p, b.zshift);
      });
      for (size_t k = 0, e = 0; k < items.size(); k = e) {
        for (e = k; e < items.size() && items[e].dst_cell == items[k].dst_cell; ++e) {
        }
        send_header[q].push_back(encode_cell_particle(items[k].dst_cell, e - k));
      }
      send_count[q] = send_header[q].size();
    }

    MPI_Alltoall(send_count.data(), 1, onika::mpi::mpi_datatype<size_t>(), recv_count.data(), 1,
                 onika::mpi::mpi_datatype<size_t>(), comm);
    for (int q = 0; q < nprocs; q++) {
      recv_header[q].resize(recv_count[q]);
    }
    annular_exchange(comm, tag, send_header, recv_header);

    // offsets of the received blocks in the ghost cells, in partner order
    std::unordered_map<uint32_t, size_t> slot;  // cell -> index in ghost_cells
    for (int q = 0; q < nprocs; q++) {
      auto& P = scheme.partners[q];
      for (uint64_t header : recv_header[q]) {
        size_t dc = 0, np = 0;
        decode_cell_particle(header, dc, np);
        if (dc >= n_cells || !g.is_ghost_cell(dc)) {
          fatal_error() << "annular_ghost_comm_scheme: received cell " << dc << " is not a ghost cell" << std::endl;
        }
        auto it = slot.try_emplace(uint32_t(dc), scheme.ghost_cells.size()).first;
        if (it->second == scheme.ghost_cells.size()) {
          scheme.ghost_cells.push_back({uint32_t(dc), 0});
        }
        auto& filled = scheme.ghost_cells[it->second].second;
        P.recv_cell.push_back(dc);
        P.recv_offset.push_back(filled);
        P.recv_first.push_back(P.recv_first.back() + np);
        filled += np;
      }
    }

    size_t n_send = 0, n_recv = 0;
    for (auto& P : scheme.partners) {
      n_send += P.send.size();
      n_recv += P.n_recv();
    }
    ldbg << "annular_ghost_comm_scheme: send " << n_send << " ghosts, receive " << n_recv << " ghosts in "
         << scheme.ghost_cells.size() << " cells" << std::endl;
  }
};

ONIKA_AUTORUN_INIT(annular_ghost_comm_scheme) {
  OperatorNodeFactory::instance()->register_factory("annular_ghost_comm_scheme",
                                                    make_grid_variant_operator<AnnularGhostCommSchemeNode>);
}
}  // namespace exaDEM

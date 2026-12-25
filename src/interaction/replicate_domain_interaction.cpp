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
#include <onika/log.h>
#include <onika/math/basic_types_stream.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

// exaNBody
#include <exanb/core/domain.h>
#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/core/parallel_grid_algorithm.h>

// exaDEM
#include <exaDEM/color_log.hpp>
#include <exaDEM/interaction/grid_cell_interaction.hpp>

namespace exaDEM {
using namespace exanb;

template <typename GridT, class = AssertGridHasFields<GridT, field::_id>>
class ReplicateDomainInteraction : public OperatorNode {
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(GridT, grid, INPUT_OUTPUT, REQUIRED);
  ADD_SLOT(Domain, domain, INPUT_OUTPUT, REQUIRED);
  ADD_SLOT(GridCellParticleInteraction, ges, INPUT_OUTPUT, REQUIRED, DocString{"Interaction list"});
  ADD_SLOT(IJK, repeat, INPUT, IJK(1, 1, 1), DocString{"Number of copies along x, y and z"});

 public:
  inline std::string documentation() const final {
    return R"EOF(
        Same as replicate_domain, but the interactions (InnerBond interfaces, contact history) are replicated too.
        Use it after an operator that reads a checkpoint (restart, read_dump_particle_fragmentation, ...).

        YAML example:

          input_data:
            - restart
            - replicate_domain_interaction:
               repeat: [ 4, 1, 1 ]

        Developer details:

          The particle id of a copy is id * number_of_copies + copy_index: the order of the ids (id_i < id_j) of a
          pair is preserved, even if the interaction crosses a periodic boundary and links two different copies.
      )EOF";
  }

  inline void execute() final {
    const IJK rep = *repeat;
    if (rep.i < 1 || rep.j < 1 || rep.k < 1) {
      color_log::error("replicate_domain_interaction", "repeat must be >= 1 in every direction");
    }
    GridT& g = *grid;
    auto& src_ges = ges->m_data;
    const IJK src_dims = g.dimension();
    const size_t src_n_cells = g.number_of_cells();

    if (g.ghost_layers() != 0) {
      color_log::mpi_error("replicate_domain_interaction", "The grid must not have ghost layers");
    }
    if (src_ges.size() != src_n_cells) {
      color_log::mpi_error("replicate_domain_interaction", "The interaction list does not match the grid");
    }
    // No early return for repeat = [1, 1, 1]: the dump reader may leave cells allocated with malloc, copying them
    // below with the allocator of the grid makes them GPU addressable.

    const auto src_cells = g.cells();
    const Vec3d dom_size = bounds_size(domain->bounds());
    const IJK dom_dims = domain->grid_dimension();
    const bool periodic[3] = {domain->periodic_boundary_x(), domain->periodic_boundary_y(),
                              domain->periodic_boundary_z()};
    const uint64_t n_copies = rep.i * rep.j * rep.k;

    // Positions of all the particles, indexed by id: the partner of an interaction can be on any MPI process.
    uint64_t n_ids = 0;
#pragma omp parallel for schedule(dynamic) reduction(max : n_ids)
    for (size_t c = 0; c < src_n_cells; c++) {
      const uint64_t* ids = src_cells[c][field::id];
      for (size_t p = 0; p < src_cells[c].size(); p++) n_ids = std::max<uint64_t>(n_ids, ids[p] + 1);
    }
    MPI_Allreduce(MPI_IN_PLACE, &n_ids, 1, MPI_UINT64_T, MPI_MAX, *mpi);
    std::vector<double> pos(3 * n_ids, 0.0);
#pragma omp parallel for schedule(dynamic)
    for (size_t c = 0; c < src_n_cells; c++) {
      for (size_t p = 0; p < src_cells[c].size(); p++) {
        const uint64_t id = src_cells[c][field::id][p];
        pos[3 * id + 0] = src_cells[c][field::rx][p];
        pos[3 * id + 1] = src_cells[c][field::ry][p];
        pos[3 * id + 2] = src_cells[c][field::rz][p];
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, pos.data(), static_cast<int>(pos.size()), MPI_DOUBLE, MPI_SUM, *mpi);

    // Copy, along one axis, of the partner of a particle located in the copy "copy": the partner is the closest
    // periodic image.
    const double size[3] = {dom_size.x, dom_size.y, dom_size.z};
    const ssize_t reps[3] = {rep.i, rep.j, rep.k};
    auto partner_copy = [&](uint64_t owner, uint64_t partner, int axis, ssize_t copy) -> ssize_t {
      if (!periodic[axis]) return copy;
      const ssize_t shift = std::lround((pos[3 * owner + axis] - pos[3 * partner + axis]) / size[axis]);
      return (copy + shift + reps[axis]) % reps[axis];
    };
    auto new_id = [&](uint64_t id, const IJK& copy) -> uint64_t {
      return id * n_copies + (copy.k * rep.j + copy.j) * rep.i + copy.i;
    };

    domain->set_bounds({domain->bounds().bmin, domain->bounds().bmin + dom_size * rep});
    domain->set_grid_dimension(dom_dims * rep);

    GridT ngrid;
    ngrid.set_offset(g.offset());
    ngrid.set_origin(g.origin());
    ngrid.set_cell_size(g.cell_size());
    const IJK dst_dims = src_dims + dom_dims * (rep - 1);
    ngrid.set_dimension(dst_dims);
    ngrid.set_max_neighbor_distance(0.0);
    ngrid.set_cell_allocator(g.cell_allocator_ptr());
    const auto& cell_allocator = ngrid.cell_allocator();
    auto dst_cells = ngrid.cells();

    GridCellParticleInteraction nges;
    auto& dst_ges = nges.m_data;
    dst_ges.resize(ngrid.number_of_cells());

    // The copies of the cells do not overlap: one iteration writes one destination cell.
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (uint64_t copy_idx = 0; copy_idx < n_copies; copy_idx++) {
      for (size_t c = 0; c < src_n_cells; c++) {
        const size_t n = src_cells[c].size();
        if (n == 0) continue;
        const IJK copy = grid_index_to_ijk(rep, copy_idx);
        const Vec3d r_shift = dom_size * copy;
        const size_t dst = grid_ijk_to_index(dst_dims, grid_index_to_ijk(src_dims, c) + dom_dims * copy);

        // particles
        dst_cells[dst].resize(n, cell_allocator);
        for (size_t p = 0; p < n; p++) {
          auto tp = src_cells[c][p];
          tp[field::rx] += r_shift.x;
          tp[field::ry] += r_shift.y;
          tp[field::rz] += r_shift.z;
          tp[field::id] = new_id(tp[field::id], copy);
          dst_cells[dst].write_tuple(p, tp);
        }

        // interactions: cell and position in the cell are updated later by update_persistent_interactions
        auto& storage = dst_ges[dst];
        storage.m_info = src_ges[c].m_info;
        storage.m_data = src_ges[c].m_data;
        for (auto& info : storage.m_info) info.pid = new_id(info.pid, copy);
        for (auto& item : storage.m_data) {
          auto& owner = item.pair_.owner();
          auto& partner = item.pair_.partner();
          const uint64_t owner_id = owner.id_;
          owner.id_ = new_id(owner_id, copy);
          const int type = item.type();
          if (type >= InteractionTypeId::FirstIdDriver && type <= InteractionTypeId::LastIdDriver) {
            continue;  // the partner is a driver, not a particle
          }
          const IJK pcopy = {partner_copy(owner_id, partner.id_, 0, copy.i),
                             partner_copy(owner_id, partner.id_, 1, copy.j),
                             partner_copy(owner_id, partner.id_, 2, copy.k)};
          partner.id_ = new_id(partner.id_, pcopy);
        }
      }
    }

    ngrid.rebuild_particle_offsets();
    g = std::move(ngrid);
    std::swap(ges->m_data, dst_ges);
    lout << "Replicate domain (particles and interactions): " << rep << std::endl;
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(replicate_domain_interaction) {
  OperatorNodeFactory::instance()->register_factory("replicate_domain_interaction",
                                                    make_grid_variant_operator<ReplicateDomainInteraction>);
}
}  // namespace exaDEM

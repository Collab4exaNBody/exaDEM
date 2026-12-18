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
#include <exanb/core/domain.h>
#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/core/parallel_grid_algorithm.h>
#include <exanb/particle_neighbors/chunk_neighbors.h>
#include <exanb/particle_neighbors/chunk_neighbors_apply.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

#include <limits>
#include <exaDEM/interaction/grid_cell_interaction.hpp>
#include <exaDEM/interaction/interaction.hpp>
#include <exaDEM/interaction/interaction_manager.hpp>
#include <exaDEM/interaction/migration_test.hpp>
#include <exaDEM/polyhedron/vertices.hpp>
#include <exaDEM/shapes.hpp>
#include <exaDEM/traversal.hpp>

namespace exaDEM {
using namespace exanb;
template <typename GridT, class = AssertGridHasFields<GridT>>
class UpdatePersistentInteractionsOperator : public OperatorNode {
  ADD_SLOT(GridT, grid, INPUT_OUTPUT, REQUIRED);
  ADD_SLOT(Domain, domain, INPUT, REQUIRED);
  ADD_SLOT(GridCellParticleInteraction, ges, INPUT_OUTPUT, DocString{"Interaction list"});
  ADD_SLOT(Traversal, traversal_real, INPUT, REQUIRED, DocString{"list of non empty cells within the current grid"});
  ADD_SLOT(double, rcut_max, INPUT, REQUIRED,
           DocString{
               "Maximum contact distance: the partner of a persistent interaction is searched within 2 * rcut_max."});

 public:
  inline std::string documentation() const final {
    return R"EOF(
        This operator updates the location (cell, position in the cell, ghost flag) of both particles of the
        persistent interactions (InnerBond) after the particles moved between cells.

        YAML example [no option]:

          - update_persistent_interactions
       )EOF";
  }

  inline std::tuple<bool, uint16_t> locate_particle_id(const uint64_t* ids, size_t n, uint64_t id) {
    for (uint16_t i = 0; i < n; i++) {
      if (ids[i] == id) {
        return {true, i};
      }
    }
    return {false, 0};
  }

  inline void execute() final {
    constexpr uint64_t InvalidId = -1;
    // Dmax = 2 * rcut_max (a diameter): used as half-size of the box around a particle to look for its partner cell.
    const double Dmax = 2 * (*rcut_max);
    auto& g = *grid;
    const auto cells = g.cells();
    const IJK dims = g.dimension();
    auto& cell_interactions = ges->m_data;

    auto [cell_ptr_sb, cell_size_sb] = traversal_real->info();
    auto cell_ptr = cell_ptr_sb;
    auto cell_size = cell_size_sb;

#pragma omp parallel
    {
#pragma omp for schedule(dynamic)
      for (size_t ci = 0; ci < cell_size; ci++) {
        size_t cell_a = cell_ptr[ci];

        CellExtraDynamicDataStorageT<PlaceholderInteraction>& storage = cell_interactions[cell_a];

        if (storage.m_data.size() == 0) {
          continue;
        }

        const unsigned int n_particles = cells[cell_a].size();
        PlaceholderInteraction* const interactions = storage.m_data.data();

        // Get data pointers
        const uint64_t* __restrict__ id_a = cells[cell_a][field::id];
        ONIKA_ASSUME_ALIGNED(id_a);
        const double* __restrict__ rx_a = cells[cell_a][field::rx];
        ONIKA_ASSUME_ALIGNED(rx_a);
        const double* __restrict__ ry_a = cells[cell_a][field::ry];
        ONIKA_ASSUME_ALIGNED(ry_a);
        const double* __restrict__ rz_a = cells[cell_a][field::rz];
        ONIKA_ASSUME_ALIGNED(rz_a);

        // note that size > 0 (otherwise -> continue)
        uint64_t previous_a_id = InvalidId;
        uint64_t previous_b_id = InvalidId;
        uint16_t previous_a_p = 0;
        uint32_t previous_b_cell = 0;
        uint16_t previous_b_p = 0;
        uint8_t previous_b_ghost = InteractionPair::NotGhost;
        for (size_t i = 0; i < storage.m_data.size(); i++) {
          // get the current interaction.
          PlaceholderInteraction& item = interactions[i];
          // verify that this interaction is a persistent interaction.
          if (!item.persistent()) {
            continue;
          }
          // get members
          auto& particle_loc_a = item.pair_.owner();
          auto& particle_loc_b = item.pair_.partner();

          uint64_t id = particle_loc_a.id_;

          // reuse data from the previous interaction if it shares the same owner particle.
          if (previous_a_id == id) {
            particle_loc_a.cell_ = cell_a;
            particle_loc_a.p_ = previous_a_p;
          } else {
            auto [find, p_a] = locate_particle_id(id_a, n_particles, id);
            particle_loc_a.cell_ = cell_a;
            particle_loc_a.p_ = p_a;

            // check error
            if (!find) {
              color_log::error("update_persistent_interactions",
                               "The particle with the particle id " + std::to_string(id) +
                                   " is not located in the cell " + std::to_string(cell_a));
            }

            // Only cache a validated lookup: on failure, invalidate so a repeated occurrence of
            // this id retries (and re-reports the error) instead of silently reusing an
            // unvalidated position.
            previous_a_id = find ? id : InvalidId;
            previous_a_p = p_a;
          }

          // reuse data from the previous interaction if it shares the same partner particle.
          if (previous_b_id == particle_loc_b.id_) {
            particle_loc_b.cell_ = previous_b_cell;
            particle_loc_b.p_ = previous_b_p;
            item.pair_.ghost_ = previous_b_ghost;
          } else {
            // looking for both cell and p values in current and other cells
            Vec3d r = {rx_a[particle_loc_a.p_], ry_a[particle_loc_a.p_], rz_a[particle_loc_a.p_]};
            AABB cover_particle = {r - Dmax, r + Dmax};
            IJK max = g.locate_cell(cover_particle.bmax);
            IJK min = g.locate_cell(cover_particle.bmin);
            bool do_continue = true;
            double best_d2 = std::numeric_limits<double>::max();
            for (int x = min.i; x <= max.i; x++) {
              for (int y = min.j; y <= max.j; y++) {
                for (int z = min.k; z <= max.k; z++) {
                  IJK next = {x, y, z};
                  if (g.contains(next)) {
                    size_t cell_b = grid_ijk_to_index(dims, next);
                    const unsigned int nb = cells[cell_b].size();
                    const uint64_t* __restrict__ id_b = cells[cell_b][field::id];
                    ONIKA_ASSUME_ALIGNED(id_b);
                    for (uint16_t p_b = 0; p_b < nb; p_b++) {
                      if (id_b[p_b] == particle_loc_b.id_) {
                        const Vec3d rb = {cells[cell_b][field::rx][p_b], cells[cell_b][field::ry][p_b],
                                          cells[cell_b][field::rz][p_b]};
                        const double d2 = norm2(rb - r);
                        if (d2 < best_d2) {
                          best_d2 = d2;
                          particle_loc_b.cell_ = cell_b;
                          particle_loc_b.p_ = p_b;
                          item.pair_.ghost_ =
                              g.is_ghost_cell(cell_b) ? InteractionPair::OwnerGhost : InteractionPair::NotGhost;
                          do_continue = false;
                        }
                        break;  // ids are unique within a cell
                      }
                    }
                  }
                }
              }
            }

            if (do_continue) {
              color_log::error(
                  "update_persistent_interactions",
                  "The particle b with the particle id " + std::to_string(particle_loc_b.id_) + " has not been found");
            }

            // Only cache a validated lookup (see rationale above for the owner cache): on
            // failure, particle_loc_b.cell_/p_ are stale (never assigned above), so they must
            // not be reused by a later interaction sharing the same (failed) id.
            previous_b_id = do_continue ? InvalidId : particle_loc_b.id_;
            previous_b_cell = particle_loc_b.cell_;
            previous_b_p = particle_loc_b.p_;
            previous_b_ghost = item.pair_.ghost_;
          }
        }
      }  //    GRID_OMP_FOR_END
    }
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(update_persistent_interactions) {
  OperatorNodeFactory::instance()->register_factory("update_persistent_interactions",
                                                    make_grid_variant_operator<UpdatePersistentInteractionsOperator>);
}
}  // namespace exaDEM

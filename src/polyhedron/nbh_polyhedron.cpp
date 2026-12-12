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

// Onika
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

// ExaNBody
#include <exanb/core/domain.h>
#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/core/parallel_grid_algorithm.h>
#include <exanb/particle_neighbors/chunk_neighbors.h>
#include <exanb/particle_neighbors/chunk_neighbors_apply.h>

// ExaDEM
#include <cassert>
#include <exaDEM/interaction/grid_cell_interaction.hpp>
#include <exaDEM/interaction/interaction.hpp>
#include <exaDEM/interaction/interaction_manager.hpp>
#include <exaDEM/interaction/migration_test.hpp>
#include <exaDEM/polyhedron/nbh_polyhedron_driver.hpp>
#include <exaDEM/polyhedron/nbh_polyhedron_pair.hpp>
#include <exaDEM/shapes.hpp>
#include <exaDEM/traversal.hpp>

namespace exaDEM {
using namespace exanb;
/** ForceOBBTree: nbh_polyhedron_obb_tree, always uses the OBB trees whatever enable_obb_tree. */
template <bool ForceOBBTree, typename GridT>
class UpdateGridCellInteractionPolyhedron : public OperatorNode {
  ADD_SLOT(GridT, grid, INPUT_OUTPUT, REQUIRED);
  ADD_SLOT(CellVertexField, cvf, INPUT, REQUIRED, DocString{"Store vertex positions for every polyhedron"});
  ADD_SLOT(Domain, domain, INPUT, REQUIRED);
  ADD_SLOT(exanb::GridChunkNeighbors, chunk_neighbors, INPUT, OPTIONAL, DocString{"Neighbor list"});
  ADD_SLOT(GridCellParticleInteraction, ges, INPUT_OUTPUT, DocString{"Interaction list"});
  ADD_SLOT(shapes, shapes_collection, INPUT_OUTPUT, REQUIRED,
           DocString{"Collection of shapes (their OBB trees are built if needed)"});
  ADD_SLOT(bool, enable_obb_tree, INPUT, false,
           DocString{"Use the OBB trees of the shapes to select the candidate vertices, edges and faces of a pair of "
                     "polyhedra. Faster for shapes with many vertices. Usually set in the global section."});
  ADD_SLOT(double, rcut_inc, INPUT, REQUIRED,
           DocString{"value added to the search distance to update neighbor list less frequently. in physical space"});
  ADD_SLOT(Drivers, drivers, INPUT, REQUIRED, DocString{"List of Drivers"});
  ADD_SLOT(Traversal, traversal_real, INPUT, REQUIRED, DocString{"list of non empty cells within the current grid"});

 public:
  inline std::string operator_name() const { return ForceOBBTree ? "nbh_polyhedron_obb_tree" : "nbh_polyhedron"; }

  inline std::string documentation() const final {
    return R"EOF(
        This function builds the list of interactions per particle (polyhedron). Interactions are between two particles or a particle and a driver. In this function, frictions and moments are updated if the interactions are still actived. Note that, a list of non-empty cells is built during this function.
        With enable_obb_tree (global variable, false by default), the candidate vertices, edges and faces of a pair
        of particles are selected with the OBB trees of the shapes, which is faster for shapes with many vertices.
        The interactions are the same. nbh_polyhedron_obb_tree always uses the OBB trees.

        YAML example:

          global:
            enable_obb_tree: true

          - nbh_polyhedron
          - nbh_polyhedron_obb_tree
       )EOF";
  }

  inline void check_slots() {
    if (drivers.has_value() && !domain->xform_is_identity()) {
      if (drivers->get_size() > 0) {
        color_log::error(operator_name(),
                         "Contact detection with drivers is deactivated when the simulation box is deformed.");
      }
    }
  }

  inline void execute() final {
    check_slots();
    auto& g = *grid;
    auto& vertex_fields = *cvf;
    const auto cells = g.cells();
    const size_t n_cells = g.number_of_cells();
    const IJK dims = g.dimension();
    auto& interactions = ges->m_data;
    const bool use_obb_tree = ForceOBBTree || *enable_obb_tree;
    if (use_obb_tree) {
      shapes_collection->build_missing_obb_trees();
    }
    const shapes& shps = *shapes_collection;
    const double rVerlet = *rcut_inc;
    const Mat3d xform = domain->xform();
    const bool is_xform = !domain->xform_is_identity();

    assert(interactions.size() == n_cells);

    if (!chunk_neighbors.has_value()) {
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < n_cells; i++) {
        interactions[i].initialize(0);
      }
      return;
    }

    auto [cell_ptr, cell_size] = traversal_real->info();
#pragma omp parallel
    {
      // local storage per thread
      PlaceholderInteraction item;
      item.clear_placeholder();
      InteractionManager manager;
      std::vector<std::pair<subBox, subBox>> intersections;  // OBB tree only
#pragma omp for schedule(dynamic)
      for (size_t ci = 0; ci < cell_size; ci++) {
        // reinit item
        item.pair_.ghost_ = InteractionPair::NotGhost;
        item.pair_.swap_ = false;
        size_t cell_a = cell_ptr[ci];
        auto& vertex_cell_a = vertex_fields[cell_a];
        IJK loc_a = grid_index_to_ijk(dims, cell_a);

        const unsigned int n_particles = cells[cell_a].size();
        CellExtraDynamicDataStorageT<PlaceholderInteraction>& storage = interactions[cell_a];

        if (n_particles == 0) {
          storage.initialize(0);
          continue;
        }

        manager.current_cell_id_ = cell_a;
        manager.current_cell_particles_ = n_particles;

        // identify ill-formed interactions and erase them.
        // safe guard to avoid processing ill-formed interactions.
        // temporary solution, ideally, ill-formed interactions should not be generated.
        std::erase_if(storage.m_data, [](auto& item) {
          constexpr bool display_warnings = false;  // set to true to display warnings about ill-formed interactions
          return !item.template consistent<display_warnings>();
        });

        assert(interaction_test::check_extra_interaction_storage_consistency(
            storage.number_of_particles(), storage.m_info.data(), storage.m_data.data()));

        const size_t data_size = storage.m_data.size();
        PlaceholderInteraction* __restrict__ const data_ptr = storage.m_data.data();

        // Extract historical interactions from storage and move them in the manager
        // manager.hist_ is cleared before extracting history.
        extract_history(manager.hist_, data_ptr, data_size);
        std::stable_sort(manager.hist_.begin(), manager.hist_.end());

        // Reset the manager, it will be filled with new interactions and updated historical interactions.
        manager.reset(n_particles);

        // Move persistent interactions in the InteractionManager
        update_persistent_interactions(manager, storage);
        manager.update_ignore_interaction();

        // Reset storage, interaction history was stored in the manager
        storage.initialize(n_particles);
        auto& info_particles = storage.m_info;

        // Get data pointers
        const uint64_t* __restrict__ id_a = cells[cell_a][field::id];
        ONIKA_ASSUME_ALIGNED(id_a);
        const auto* __restrict__ rx_a = cells[cell_a][field::rx];
        ONIKA_ASSUME_ALIGNED(rx_a);
        const auto* __restrict__ ry_a = cells[cell_a][field::ry];
        ONIKA_ASSUME_ALIGNED(ry_a);
        const auto* __restrict__ rz_a = cells[cell_a][field::rz];
        ONIKA_ASSUME_ALIGNED(rz_a);
        const auto* __restrict__ t_a = cells[cell_a][field::type];
        ONIKA_ASSUME_ALIGNED(t_a);
        const auto* __restrict__ h_a = cells[cell_a][field::homothety];
        ONIKA_ASSUME_ALIGNED(h_a);
        const auto* __restrict__ orient_a = cells[cell_a][field::orient];
        ONIKA_ASSUME_ALIGNED(orient_a);

        // Define a function to add a new interaction if a contact is possible.
        auto add_contact = [&manager](PlaceholderInteraction& item, int sub_i, int sub_j) -> void {
          item.pair_.pi_.sub_ = sub_i;
          item.pair_.pj_.sub_ = sub_j;
          item.reset();
          manager.add_item(item);
        };

        // Fill particle ids in the interaction storage
        for (size_t it = 0; it < n_particles; it++) {
          info_particles[it].pid = id_a[it];
        }

        // First, interaction between a polyhedron and a driver
        if (drivers.has_value()) {
          auto& drvs = *drivers;
          auto& pi = item.i();       // particle i (id, cell id, particle position, sub vertex)
          auto& pd = item.driver();  // particle driver (id, cell id, particle position, sub vertex)
          pi.cell_ = cell_a;
          // By default, if the interaction is between a particle and a driver
          // Data about the particle j is set to -1
          // Except for id_j that contains the driver id
          pd.id_ = -1;
          pd.cell_ = -1;
          pd.p_ = -1;
          for (size_t drvs_idx = 0; drvs_idx < drvs.get_size(); drvs_idx++) {
            pd.id_ = drvs_idx;  // we store the driver idx
            if (drvs.type(drvs_idx) == DRIVER_TYPE::UNDEFINED) {
              continue;
            }
            drvs.apply(drvs_idx, [&](auto& driver) {
              using DriverT = std::decay_t<decltype(driver)>;
              if constexpr (std::is_same_v<DriverT, RShapeDriver>) {
                add_driver_interaction(driver, cell_a, add_contact, item, n_particles, rVerlet, t_a, id_a, rx_a, ry_a,
                                       rz_a, vertex_cell_a, h_a, orient_a, shps.data());
              } else {
                item.pair_.type_ = InteractionTypeId::vertex_driver(get_type<DriverT>());
                add_driver_interaction(driver, add_contact, item, n_particles, rVerlet, t_a, id_a, vertex_cell_a, h_a,
                                       shps.data());
              }
            });
          }
        }

        // Second, we add interactions between two polyhedra.

        apply_cell_particle_neighbors(*grid, *chunk_neighbors, cell_a, loc_a, std::false_type() /* not symetric */,
                                      [&g, &vertex_fields, &cells, cell_a, &item, &shps, rVerlet, id_a, h_a, rx_a, ry_a,
                                       rz_a, t_a, orient_a, &vertex_cell_a, &add_contact, &manager, xform,
                                       is_xform, use_obb_tree, &intersections](size_t p_a, size_t cell_b, unsigned int p_b, size_t p_nbh_index) {
                                        // default value of the interaction studied (A or i -> B or j)
                                        const uint64_t id_nbh = cells[cell_b][field::id][p_b];
                                        item.pair_.ghost_ = InteractionPair::NotGhost;
                                        item.pair_.swap_ = false;

                                        if (id_a[p_a] >= id_nbh) {
                                          return;
                                        }

                                        // skip ignored interactions, example if particles are sticked together and the
                                        // interaction is already processed in the other direction.
                                        if (manager.skip_ignored_pair(p_a, id_nbh)) {
                                          return;
                                        }

                                        if (g.is_ghost_cell(cell_b)) {
                                          item.pair_.ghost_ = InteractionPair::OwnerGhost;
                                        }

                                        VertexField& vertex_cell_b = vertex_fields[cell_b];
                                        Vec3d r = {rx_a[p_a], ry_a[p_a], rz_a[p_a]};
                                        Vec3d r_nbh = {cells[cell_b][field::rx][p_b], cells[cell_b][field::ry][p_b],
                                                       cells[cell_b][field::rz][p_b]};
                                        if (is_xform) {
                                          r = xform * r;
                                          r_nbh = xform * r_nbh;
                                        }

                                        PolyhedronPairSide side_a = {
                                            id_a[p_a],     uint32_t(cell_a), uint16_t(p_a),  r,
                                            orient_a[p_a], h_a[p_a],         shps[t_a[p_a]], {p_a, vertex_cell_a}};
                                        PolyhedronPairSide side_b = {id_nbh,
                                                                     uint32_t(cell_b),
                                                                     uint16_t(p_b),
                                                                     r_nbh,
                                                                     cells[cell_b][field::orient][p_b],
                                                                     cells[cell_b][field::homothety][p_b],
                                                                     shps[cells[cell_b][field::type][p_b]],
                                                                     {p_b, vertex_cell_b}};
                                        if (use_obb_tree) {
                                          add_polyhedron_pair_interactions_obb_tree(side_a, side_b, rVerlet, item,
                                                                                    add_contact, intersections);
                                        } else {
                                          add_polyhedron_pair_interactions(side_a, side_b, rVerlet, item, add_contact);
                                        }
                                      });

        manager.update_extra_storage<true>(storage);
        assert(interaction_test::check_extra_interaction_storage_consistency(
            storage.number_of_particles(), storage.m_info.data(), storage.m_data.data()));
        assert(migration_test::check_info_value(storage.m_info.data(), storage.m_info.size(), 1e6));
      }  // GRID_OMP_FOR_END
    }
  }
};

template <class GridT>
using NbhPolyhedron = UpdateGridCellInteractionPolyhedron<false, GridT>;
template <class GridT>
using NbhPolyhedronOBBTree = UpdateGridCellInteractionPolyhedron<true, GridT>;

// === register factories ===
ONIKA_AUTORUN_INIT(nbh_polyhedron) {
  OperatorNodeFactory::instance()->register_factory("nbh_polyhedron", make_grid_variant_operator<NbhPolyhedron>);
  OperatorNodeFactory::instance()->register_factory("nbh_polyhedron_obb_tree",
                                                    make_grid_variant_operator<NbhPolyhedronOBBTree>);
}
}  // namespace exaDEM

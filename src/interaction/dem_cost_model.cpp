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

#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

// exaNBody

#include <exanb/core/cell_costs.h>
#include <exanb/core/domain.h>
#include <exanb/core/grid.h>
#include <exanb/core/grid_fields.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/core/parallel_grid_algorithm.h>

// exaDEM

#include <exaDEM/interaction/grid_cell_interaction.hpp>
#include <exaDEM/interaction/interaction.hpp>

namespace exaDEM {
using namespace exanb;
// Relative cost of each interaction type (indexed by InteractionTypeId)
static constexpr double kTypeCost[InteractionTypeId::NTypes] = {
    1, 3, 5, 4,        // vertex-vertex, vertex-edge, vertex-face, edge-edge
    1, 1, 1,           // vertex-cylinder, vertex-surface, vertex-ball
    1, 3, 5, 4, 3, 5,  // rshape driver: vv, ve, vf, ee, ev, fv
    1};                // inner bond

template <class GridT>
class DEMCostModel : public OperatorNode {
  ADD_SLOT(GridT, grid, INPUT, REQUIRED);
  ADD_SLOT(CellCosts, cell_costs, OUTPUT);
  ADD_SLOT(GridCellParticleInteraction, ges, INPUT_OUTPUT, DocString{"Interaction list"});

 public:
  inline void execute() final {
    GridT& grid = *(this->grid);
    CellCosts& cell_costs = *(this->cell_costs);
    const int ghost_layers = grid.ghost_layers();

    // Warning: for correctness we only account for inner cells (not ghost
    // cells)
    IJK grid_dims = grid.dimension();
    auto cells = grid.cells();
    cell_costs.m_block.start = grid.offset() + ghost_layers;
    cell_costs.m_block.end = (grid.offset() + grid_dims) - ghost_layers;

    assert(cell_costs.m_block.end.i >= cell_costs.m_block.start.i);
    assert(cell_costs.m_block.end.j >= cell_costs.m_block.start.j);
    assert(cell_costs.m_block.end.k >= cell_costs.m_block.start.k);

    IJK dims = dimension(cell_costs.m_block);
    const size_t n_cells = grid_cell_count(dims);
    cell_costs.m_costs.resize(n_cells, 0.);
    auto& interactions = ges->m_data;
    const bool skip_interaction = interactions.empty();

#pragma omp parallel
    {
      GRID_OMP_FOR_BEGIN(dims, i, loc, schedule(static)) {
        const size_t cell_i = grid_ijk_to_index(grid_dims, loc + ghost_layers);
        const size_t N = cells[cell_i].size();
        double I = 0.;
        if (!skip_interaction) {
          CellExtraDynamicDataStorageT<PlaceholderInteraction>& storage = interactions[cell_i];
          auto* __restrict__ data = storage.m_data.data();
          size_t size = storage.m_data.size();
          for (size_t j = 0; j < size; j++) {
            const auto type = data[j].type();
            if (type < InteractionTypeId::NTypes) {
              I += kTypeCost[type];
            }
          }
        }
        double cost = 3 * N + 1;
        if (N > 0) cost += (I * I) / N;
        cell_costs.m_costs[i] = cost;
      }
      GRID_OMP_FOR_END
    }
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(dem_cost_model) {
  OperatorNodeFactory::instance()->register_factory("dem_cost_model", make_grid_variant_operator<DEMCostModel>);
}
}  // namespace exaDEM

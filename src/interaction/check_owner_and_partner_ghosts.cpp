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

#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <mpi.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

#include <exaDEM/interaction/grid_cell_interaction.hpp>
#include <exaDEM/interaction/interaction.hpp>
#include <exaDEM/shape_detection.hpp>
#include <exaDEM/shapes.hpp>

namespace exaDEM {
using namespace exanb;
template <typename GridT, class = AssertGridHasFields<GridT>>
class CheckOwnerPartnerGhosts : public OperatorNode {
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(GridT, grid, INPUT, REQUIRED);
  ADD_SLOT(GridCellParticleInteraction, ges, INPUT, REQUIRED, DocString{"Interaction list"});

 public:
  inline std::string documentation() const final {
    return R"EOF(
        This operator displays, for each interaction type, the number of OwnerGhost and PartnerGhost interactions
        (summed over all MPI processes). Both numbers should be equal.

        YAML example [no option]:

          - check_owner_partner_ghosts
       )EOF";
  }

  inline void execute() final {
    auto& cells = ges->m_data;

    constexpr int N = InteractionTypeId::NTypes;
    // val[type]: OwnerGhost, val[N + type]: PartnerGhost
    std::vector<int> val(2 * N, 0);
    for (size_t i = 0; i < cells.size(); i++) {
      for (auto& item : cells[i].m_data) {
        int type = item.type();
        if (item.pair_.ghost_ == InteractionPair::OwnerGhost) {
          val[type] += 1;
        } else if (item.pair_.ghost_ == InteractionPair::PartnerGhost) {
          val[N + type] += 1;
        }
      }
    }

    int rank;
    MPI_Comm_rank(*mpi, &rank);
    MPI_Reduce(rank == 0 ? MPI_IN_PLACE : val.data(), val.data(), val.size(), MPI_INT, MPI_SUM, 0, *mpi);

    std::vector<std::string> names = {
        "* Vertex - Vertex           = ", "* Vertex - Edge             = ", "* Vertex - Face             = ",
        "* Edge   - Edge             = ", "* Vertex - Cylinder         = ", "* Vertex - Surface          = ",
        "* Vertex - Ball             = ", "* Vertex - Vertex (Driver)  = ", "* Vertex - Edge (Driver)    = ",
        "* Vertex - Face (Driver)    = ", "* Edge   - Edge (Driver)    = ", "* Edge (Driver) - Vertex    = ",
        "* Face (Driver) - Vertex    = ", "* Inner Bond               = "};

    lout << "=====================================================" << std::endl;
    lout << "* Ghost type of interaction = owner / partner / error" << std::endl;
    static_assert(N == 14, "update the names");
    for (int i = 0; i < N; i++) {
      lout << names[i] << val[i] << " / " << val[N + i] << " / " << val[i] - val[N + i] << std::endl;
    }
    lout << "=====================================================" << std::endl;
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(check_owner_partner_ghosts) {
  OperatorNodeFactory::instance()->register_factory("check_owner_partner_ghosts",
                                                    make_grid_variant_operator<CheckOwnerPartnerGhosts>);
}
}  // namespace exaDEM

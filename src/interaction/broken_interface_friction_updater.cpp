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

#include <exaDEM/classifier/classifier.hpp>
#include <exaDEM/forcefield/contact_force.hpp>
#include <exaDEM/forcefield/contact_parameters.hpp>
#include <exaDEM/forcefield/multimat_parameters.hpp>
#include <exaDEM/interface/interface.hpp>
#include <exanb/core/grid_fields.h>

namespace exaDEM {
using namespace exanb;
template <typename GridT, class = AssertGridHasFields<GridT>>
class BrokenInterfaceFrictionUpdater : public OperatorNode {
  // attributes processed during computation
  ADD_SLOT(GridT, grid, INPUT, REQUIRED);
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(Classifier, ic, INPUT_OUTPUT, DocString{"Interaction lists classified according to their types"});
  ADD_SLOT(MultiMatParamsT<ContactParams>, multimat_cp, INPUT, REQUIRED,
           DocString{"List of contact parameters for simulations with multiple materials"});
  ADD_SLOT(InterfaceManager, im, INPUT_OUTPUT, DocString{"Interfaces built from the InnerBond interactions"});
  ADD_SLOT(double, physical_time, INPUT, REQUIRED, DocString{"Current physical time."});

 public:
  inline std::string documentation() const final {
    return R"EOF(
        This operator modify the cumulated friction [stored in interfactions] if an interface is broken.
        These interactions will be transformed in VertexVertex interactions [unclassify operator]

        friction = min(friction, mu * fn)

        YAML example [no option]:

          - broken_interface_friction_updater
      )EOF";
  }

  inline void execute() final {
    auto& interfaces = *im;
    const MultiMatContactParamsTAccessor<ContactParams> cp = multimat_cp->get_multimat_accessor();
    auto data_view = ic->get_sticked_interaction_wrapper();
    auto [dn_sb, cp_sb, fn_sb, ft_sb] = ic->contact_state(InteractionTypeId::InnerBondId);
    auto dn_ptr = dn_sb;
    auto fn_ptr = fn_sb;
    auto ft_ptr = ft_sb;
    auto cells = grid->cells();

    // No copy from GPU if the data has not been touched by the GPU
#pragma omp parallel for
    for (size_t i = 0; i < interfaces.size(); i++) {
      // If the interface is broken, we need to update the friction of the interactions and break them
      if (interfaces.break_interface_[i] == true) {
        auto [offset, size] = interfaces.data_[i];
        auto type_a = cells[data_view[attr::cell_i][offset]][field::group][data_view[attr::p_i][offset]];
        auto type_b = cells[data_view[attr::cell_j][offset]][field::group][data_view[attr::p_j][offset]];

        const double mu = cp(type_a, type_b).mu_;
        uint8_t* __restrict__ unbroken = data_view[attr::unbroken].data();
        Vec3d* __restrict__ friction = data_view[attr::friction].data();

        for (size_t j = 0; j < size; j++) {
          size_t idx = j + offset;
          unbroken[idx] = false;  // mark the interaction as broken.
          // Note that broken interactions will be transformed in VertexVertex interactions by the unclassify operator.
          // so we need to use the contact parameters of VertexVertex interactions.
          double ft = norm(ft_ptr[idx]);
          // ft_threshold depends on the normal force.
          double ft_threshold = mu * norm(fn_ptr[idx]);

          // If the friction is higher than the threshold.
          // We need to reduce it to the threshold
          if (ft > ft_threshold && ft > 0) {
            friction[idx] = ft_ptr[idx] * ft_threshold / ft;
          }
          // If the normal force is zero, we need to set the friction to zero.
          if (dn_ptr[idx] > 0) {
            friction[idx] = Vec3d{0, 0, 0};
          }
        }
      }
    }
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(broken_interface_friction_updater) {
  OperatorNodeFactory::instance()->register_factory("broken_interface_friction_updater",
                                                    make_grid_variant_operator<BrokenInterfaceFrictionUpdater>);
}
}  // namespace exaDEM

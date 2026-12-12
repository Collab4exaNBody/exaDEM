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

#include <exaDEM/classifier/classifier.hpp>
#include <exaDEM/interface/interface.hpp>

namespace exaDEM {
using namespace exanb;
class UpdateInterfaces : public OperatorNode {
  ADD_SLOT(Classifier, ic, INPUT, DocString{"Interaction lists classified according to their types"});
  ADD_SLOT(InterfaceManager, im, INPUT_OUTPUT, DocString{"Interfaces built from the InnerBond interactions"});
  ADD_SLOT(InterfaceBuildManager, ibm, PRIVATE, DocString{"Temporary buffer used to build the interfaces"});
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);

 public:
  inline std::string documentation() const final {
    return R"EOF(
        This operator groups InnerBond interactions into Interface objects.

        YAML example [no option]:

          - update_interfaces

        Developer details:

          InnerBond interactions sharing the same pair of particles (id_i, id_j) are stored
          contiguously and form one Interface, described by the index of its first interaction
          and its number of interactions. Interfaces managed by another MPI process (partner
          ghosts) are skipped.
      )EOF";
  }

  inline void execute() final {
    auto& build_manager = *ibm;
    auto& manager = *im;
    ClassifierContainer<InteractionType::InnerBond>& interactions =
        ic->get_data<InteractionType::InnerBond>(InteractionTypeId::InnerBondId);
    build_manager.data_.clear();
    manager.partner_ghost_data_.clear();

    build_interfaces(interactions, build_manager.data_, manager.partner_ghost_data_);

    int n_interfaces = build_manager.data_.size();
    int total_interfaces = 0;
    MPI_Reduce(&n_interfaces, &total_interfaces, 1, MPI_INT, MPI_SUM, 0, *mpi);
    ldbg << "Number of interfaces: " << total_interfaces << std::endl;

    manager.resize(build_manager.data_.size());
    std::memcpy(manager.data_.data(), build_manager.data_.data(), build_manager.data_.size() * sizeof(Interface));
    assert(check_interface_consistency(build_manager, interactions));
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(update_interfaces) {
  OperatorNodeFactory::instance()->register_factory("update_interfaces", make_simple_operator<UpdateInterfaces>);
}
}  // namespace exaDEM
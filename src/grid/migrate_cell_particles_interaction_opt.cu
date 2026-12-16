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
#include <onika/scg/operator_factory.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exaDEM/interaction/placeholder_interaction.hpp>
#include <exaDEM/particle_motion/migrate_particles_es_opt.hpp>

namespace exaDEM {
using namespace exanb;
// CPU (OpenMP) optimized version of migrate_cell_particles_interaction
template <class GridT>
using MigrateCellParticlesInteractionOpt =
    particle_motion::MigrateCellParticlesESOpt<GridT, exaDEM::PlaceholderInteraction, false>;
// GPU version of migrate_cell_particles_interaction : particle data is packed, located and inserted by GPU kernels
// (falls back to CPU without GPU)
template <class GridT>
using MigrateCellParticlesInteractionGPU =
    particle_motion::MigrateCellParticlesESOpt<GridT, exaDEM::PlaceholderInteraction, true>;

// === register factories ===
ONIKA_AUTORUN_INIT(migrate_cell_particles_interaction_opt) {
  OperatorNodeFactory::instance()->register_factory("migrate_cell_particles_interaction_opt",
                                                    make_grid_variant_operator<MigrateCellParticlesInteractionOpt>);
  OperatorNodeFactory::instance()->register_factory("migrate_cell_particles_interaction_gpu",
                                                    make_grid_variant_operator<MigrateCellParticlesInteractionGPU>);
}
}  // namespace exaDEM

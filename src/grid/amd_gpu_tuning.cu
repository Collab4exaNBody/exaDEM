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

// onika
#include <onika/cuda/cuda_context.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

// exaNBody
#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>

// exaDEM
#include <exaDEM/color_log.hpp>

#include <string>

namespace exaDEM {
using namespace exanb;

/**
 * @brief Memory settings of the particle fields for AMD GPUs.
 * On MI250X (gfx90a), sets the storage of the cells to coarse-grained memory, required by atomic_add_field (atomic.h).
 */
template <typename GridT>
class AmdGpuTuning : public OperatorNode {
  ADD_SLOT(GridT, grid, INPUT_OUTPUT, REQUIRED);

 public:
  inline std::string documentation() const final {
    return R"EOF(
        Memory settings of the particle fields for AMD GPUs. On MI250X, the storage of every cell is set to
        coarse-grained memory (hipMemAdvise), as required by the hardware atomic additions of the contact forces.
        Must be called after every operator that reallocates the cells. Does nothing on other targets.

        YAML example:

          - amd_gpu_tuning
       )EOF";
  }

  inline void execute() final {
#ifdef ONIKA_HIP_VERSION
    const auto* ctx = global_cuda_ctx();
    if (ctx == nullptr || !ctx->has_devices()) return;
    const auto& device = ctx->m_devices[0];
    const std::string arch = device.m_deviceProp.gcnArchName;  // e.g. gfx90a:sramecc+:xnack+
    if (arch.rfind("gfx90a", 0) != 0) return;

    const auto* cells = grid->cells();
    const auto& allocator = grid->cell_allocator();
    const size_t n_cells = grid->number_of_cells();
    const int device_id = device.device_id;
    size_t n_errors = 0;

#pragma omp parallel for schedule(guided) reduction(+ : n_errors)
    for (size_t i = 0; i < n_cells; i++) {
      void* ptr = cells[i].storage_ptr();
      if (ptr == nullptr) continue;
      const size_t size = cells[i].storage_size(allocator);
      if (hipMemAdvise(ptr, size, hipMemAdviseSetCoarseGrain, device_id) != hipSuccess) n_errors++;
    }

    if (n_errors > 0) {
      color_log::mpi_error("amd_gpu_tuning", "hipMemAdvise(SetCoarseGrain) failed for " + std::to_string(n_errors) +
                                                 " cells: contact forces would be lost on this GPU.");
    }
#endif
  }
};

// === register factory ===
ONIKA_AUTORUN_INIT(amd_gpu_tuning) {
  OperatorNodeFactory::instance()->register_factory("amd_gpu_tuning", make_grid_variant_operator<AmdGpuTuning>);
}
}  // namespace exaDEM

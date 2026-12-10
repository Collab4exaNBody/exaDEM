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
#pragma once

#include <onika/parallel/block_parallel_for.h>
#include <onika/parallel/parallel_execution_context.h>

#include <exaDEM/drivers.hpp>

namespace exaDEM {

// One block per driver type, the threads of a block loop over the drivers of that type.
template <typename FuncT>
struct ComputeDriversFunc {
  DriversGPUAccessor drvs_;
  FuncT func_;

  template <size_t N = 0>
  ONIKA_HOST_DEVICE_FUNC inline void apply_type(long block_idx) const {
    if (block_idx == N) {
      auto* __restrict__ drivers = drvs_.data_.get_nth_const<N>();
      const size_t n = drvs_.data_size_.get_nth_const<N>();
      ONIKA_CU_BLOCK_SIMD_FOR(size_t, i, 0, n) { func_(drivers[i]); }
    } else if constexpr (N + 1 < DRIVER_TYPE_SIZE) {
      apply_type<N + 1>(block_idx);
    }
  }

  ONIKA_HOST_DEVICE_FUNC inline void operator()(long block_idx) const { apply_type(block_idx); }
};

template <class FuncT>
inline void compute_drivers(Drivers& drivers, FuncT& func, onika::parallel::ParallelExecutionContext* exec_ctx) {
  ComputeDriversFunc<FuncT> wrapper{DriversGPUAccessor(drivers), func};
  onika::parallel::block_parallel_for(DRIVER_TYPE_SIZE, wrapper, exec_ctx, onika::parallel::BlockParallelForOptions{});
}
}  // namespace exaDEM

namespace onika {
namespace parallel {
template <typename FuncT>
struct BlockParallelForFunctorTraits<exaDEM::ComputeDriversFunc<FuncT>> {
  static inline constexpr bool RequiresBlockSynchronousCall = false;
  static inline constexpr bool CudaCompatible = true;
};
}  // namespace parallel
}  // namespace onika

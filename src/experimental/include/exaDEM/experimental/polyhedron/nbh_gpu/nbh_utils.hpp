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

// onika
#include <onika/cuda/cuda_context.h>
#include <onika/oarray.h>
#include <onika/parallel/parallel_for.h>

// exaDEM
#include <exaDEM/classifier/classifier_dispatcher.hpp>

namespace exaDEM {
typedef onika::oarray_t<int, InteractionTypeId::NTypes> InteractionTypePerCellCounter;
typedef onika::oarray_t<ClassifierContainer<InteractionType::ParticleParticle>::View, InteractionTypeId::NTypesPP>
    InteractionParticleAccessor;

ONIKA_HOST_DEVICE_FUNC inline InteractionTypePerCellCounter operator+(const InteractionTypePerCellCounter& a,
                                                                      const InteractionTypePerCellCounter& b) {
  InteractionTypePerCellCounter res;
  for (size_t i = 0; i < InteractionTypeId::NTypes; i++) {
    res[i] = a[i] + b[i];
  }
  return res;
}

ONIKA_HOST_DEVICE_FUNC inline InteractionTypePerCellCounter operator-(const InteractionTypePerCellCounter& a,
                                                                      const InteractionTypePerCellCounter& b) {
  InteractionTypePerCellCounter res;
  for (size_t i = 0; i < InteractionTypeId::NTypes; i++) {
    res[i] = a[i] - b[i];
  }
  return res;
}

/**
 * @brief True if every GPU supports concurrentManagedAccess, i.e. the host may access managed memory while GPU work
 * is pending. Otherwise, the host must wait for the pending GPU work first.
 */
inline bool host_can_access_managed_memory_during_gpu_work(const onika::cuda::CudaContext* ctx) {
#ifdef ONIKA_CUDA_VERSION
  if (ctx != nullptr) {
    for (const auto& device : ctx->m_devices) {
      if (!device.m_deviceProp.concurrentManagedAccess) {
        return false;
      }
    }
  }
#endif
  return true;
}

inline void debug_print(InteractionTypePerCellCounter& in) {
  std::cout << "VertexVertex = " << in[InteractionTypeId::VertexVertex] << std::endl;
  std::cout << "VertexEdge   = " << in[InteractionTypeId::VertexEdge] << std::endl;
  std::cout << "VertexFace   = " << in[InteractionTypeId::VertexFace] << std::endl;
  std::cout << "EdgeEdge     = " << in[InteractionTypeId::EdgeEdge] << std::endl;
}

inline void debug_print(InteractionTypePerCellCounter& in1, InteractionTypePerCellCounter& in2) {
  InteractionTypePerCellCounter sum;
  for (size_t i = 0; i < InteractionTypeId::NTypes; i++) {
    sum[i] = in1[i] + in2[i];
  }
  debug_print(sum);
}

struct PrefixSumInteractionTypePerCellCounter {
  //  WARNING (TEMPORARY): mutable workaround for onika::cuda::span's const
  mutable onika::cuda::span<InteractionTypePerCellCounter> offset_;
  onika::cuda::span<InteractionTypePerCellCounter> size_;
  size_t n_elem_;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t id) const {
    offset_[0][id] = 0;
    for (size_t i = 1; i < n_elem_; i++) {
      offset_[i][id] = offset_[i - 1][id] + size_[i - 1][id];
    }
  }
};

// complètement temporaire avec le const_cast, à remplacer
template <typename T>
inline onika::cuda::span<T> to_span(const onika::memory::CudaMMVector<T>& vec) {
  auto& v = const_cast<onika::memory::CudaMMVector<T>&>(vec);
  return {onika::cuda::vector_data(v), onika::cuda::vector_size(v)};
}

template <typename T>
inline onika::cuda::span<T> to_span(const std::vector<T>& vec) {
  auto& v = const_cast<std::vector<T>&>(vec);
  return {v.data(), v.size()};
}

/**
 * @brief Swap two values on host or device.
 * @tparam T Type of the variables to swap
 * @param a First variable
 * @param b Second variable
 */
template <typename T>
ONIKA_HOST_DEVICE_FUNC inline void gpu_swap(T& a, T& b) {
  // Temporary storage for the swap
  T tmp = a;
  a = b;
  b = tmp;
}
}  // namespace exaDEM

namespace onika {
namespace parallel {
template <>
struct ParallelForFunctorTraits<exaDEM::PrefixSumInteractionTypePerCellCounter> {
  static inline constexpr bool RequiresBlockSynchronousCall = false;
  static inline constexpr bool CudaCompatible = true;
};
}  // namespace parallel
}  // namespace onika

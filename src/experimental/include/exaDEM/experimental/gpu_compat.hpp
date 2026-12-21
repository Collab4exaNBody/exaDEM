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
// CUDA / HIP runtime calls that onika does not wrap.
#include <onika/cuda/cuda_context.h>
#include <cstring>

#ifdef ONIKA_CUDA_VERSION
#include <exaDEM/cub.hpp>
#ifndef ONIKA_HIP_VERSION
#include <thrust/iterator/counting_iterator.h>
#endif
#endif

namespace exaDEM {
namespace gpu {

#if defined(ONIKA_HIP_VERSION)
inline constexpr int kCpuDeviceId = hipCpuDeviceId;
#elif defined(ONIKA_CUDA_VERSION)
inline constexpr int kCpuDeviceId = cudaCpuDeviceId;
#else
inline constexpr int kCpuDeviceId = -1;
#endif

/** @brief Prefetches managed memory to `device` (kCpuDeviceId: back to the host). No-op without GPU support. */
inline onikaError_t prefetch(const void* ptr, size_t size, int device, onikaStream_t stream) {
#if defined(ONIKA_HIP_VERSION)
  return hipMemPrefetchAsync(ptr, size, device, stream);
#elif defined(ONIKA_CUDA_VERSION)
#if CUDART_VERSION >= 13000
  cudaMemLocation loc = {(device == cudaCpuDeviceId) ? cudaMemLocationTypeHost : cudaMemLocationTypeDevice,
                         (device == cudaCpuDeviceId) ? 0 : device};
  return cudaMemPrefetchAsync(ptr, size, loc, 0, stream);
#else
  return cudaMemPrefetchAsync(ptr, size, device, stream);
#endif
#else
  return onikaError_t(0);
#endif
}

inline onikaError_t memset_async(void* ptr, int value, size_t size, onikaStream_t stream) {
#if defined(ONIKA_HIP_VERSION)
  hipError_t err = hipMemsetAsync(ptr, value, size, stream);
  if (err == hipErrorInvalidValue) {
    (void)hipGetLastError();
    err = hipStreamSynchronize(stream);
    if (err == hipSuccess) {
      std::memset(ptr, value, size);
    }
  }
  return err;
#elif defined(ONIKA_CUDA_VERSION)
  return cudaMemsetAsync(ptr, value, size, stream);
#else
  std::memset(ptr, value, size);
  return onikaError_t(0);
#endif
}

#ifdef ONIKA_CUDA_VERSION
inline onikaError_t get_last_error() {
#ifdef ONIKA_HIP_VERSION
  return hipGetLastError();
#else
  return cudaGetLastError();
#endif
}

inline const char* error_string(onikaError_t e) {
#ifdef ONIKA_HIP_VERSION
  return hipGetErrorString(e);
#else
  return cudaGetErrorString(e);
#endif
}

#ifdef ONIKA_HIP_VERSION
template <typename T>
using counting_iterator = cub::CountingInputIterator<T>;
#else
template <typename T>
using counting_iterator = thrust::counting_iterator<T>;
#endif
#endif

}  // namespace gpu
}  // namespace exaDEM

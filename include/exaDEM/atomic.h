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

#include <onika/cuda/cuda.h>
#include <onika/math/basic_types.h>
#include <exaDEM/basic_type.hpp>

namespace exaDEM {
/**
 * @brief Atomically adds a value to a double (thread safe on CPU and GPU, see Onika).
 */
ONIKA_HOST_DEVICE_FUNC
inline void atomic_add(double& val, double add) { ONIKA_CU_ATOMIC_ADD(val, add); }

/**
 * @brief Atomically adds each component of a Vec3d to another Vec3d.
 */
ONIKA_HOST_DEVICE_FUNC
inline void atomic_add(Vec3d& val, const Vec3d& add) {
  ONIKA_CU_ATOMIC_ADD(val.x, add.x);
  ONIKA_CU_ATOMIC_ADD(val.y, add.y);
  ONIKA_CU_ATOMIC_ADD(val.z, add.z);
}

/**
 * @brief atomic_add where, on CUDA, the lanes of a warp adding to the same address first sum their values,
 * then a single lane does the atomic add. Use it when many threads add to few addresses (e.g. drivers).
 */
ONIKA_HOST_DEVICE_FUNC
inline void atomic_add_aggregated(Vec3d& val, const Vec3d& add) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const unsigned int peers = __match_any_sync(__activemask(), reinterpret_cast<unsigned long long>(&val));
  Vec3d sum = {0, 0, 0};
  for (unsigned int m = peers; m != 0; m &= m - 1) {
    const int src = __ffs(m) - 1;
    sum.x += __shfl_sync(peers, add.x, src);
    sum.y += __shfl_sync(peers, add.y, src);
    sum.z += __shfl_sync(peers, add.z, src);
  }
  unsigned int lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  if (lane == static_cast<unsigned int>(__ffs(peers) - 1)) {
    atomic_add(val, sum);
  }
#else
  atomic_add(val, add);
#endif
}

/**
 * @brief Atomically sets val to max(val, a) for doubles (thread safe on CPU and GPU).
 * CUDA/HIP have no native atomicMax for double, so a compare-and-swap loop is used on the device.
 */
ONIKA_HOST_DEVICE_FUNC
inline void atomic_max(double& val, double a) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  unsigned long long int* address = reinterpret_cast<unsigned long long int*>(&val);
  unsigned long long int old = *address;
  unsigned long long int assumed;
  do {
    assumed = old;
    if (__longlong_as_double(assumed) >= a) {
      return;
    }
    old = atomicCAS(address, assumed, __double_as_longlong(a));
  } while (assumed != old);
#else
  ONIKA_CU_ATOMIC_MAX(val, a);
#endif
}

ONIKA_HOST_DEVICE_FUNC
static inline void mat3d_atomic_add_contribution(Mat3d& dst, const Mat3d& src) {
  ONIKA_CU_ATOMIC_ADD(dst.m11, src.m11);
  ONIKA_CU_ATOMIC_ADD(dst.m12, src.m12);
  ONIKA_CU_ATOMIC_ADD(dst.m13, src.m13);
  ONIKA_CU_ATOMIC_ADD(dst.m21, src.m21);
  ONIKA_CU_ATOMIC_ADD(dst.m22, src.m22);
  ONIKA_CU_ATOMIC_ADD(dst.m23, src.m23);
  ONIKA_CU_ATOMIC_ADD(dst.m31, src.m31);
  ONIKA_CU_ATOMIC_ADD(dst.m32, src.m32);
  ONIKA_CU_ATOMIC_ADD(dst.m33, src.m33);
}

ONIKA_HOST_DEVICE_FUNC
static inline void mat3d_atomic_add_block_contribution(Mat3d& dst, const Mat3d& src) {
  ONIKA_CU_BLOCK_ATOMIC_ADD(dst.m11, src.m11);
  ONIKA_CU_BLOCK_ATOMIC_ADD(dst.m12, src.m12);
  ONIKA_CU_BLOCK_ATOMIC_ADD(dst.m13, src.m13);
  ONIKA_CU_BLOCK_ATOMIC_ADD(dst.m21, src.m21);
  ONIKA_CU_BLOCK_ATOMIC_ADD(dst.m22, src.m22);
  ONIKA_CU_BLOCK_ATOMIC_ADD(dst.m23, src.m23);
  ONIKA_CU_BLOCK_ATOMIC_ADD(dst.m31, src.m31);
  ONIKA_CU_BLOCK_ATOMIC_ADD(dst.m32, src.m32);
  ONIKA_CU_BLOCK_ATOMIC_ADD(dst.m33, src.m33);
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
/**
 * @brief Segmented sum over the lanes of an AMD wavefront (64 lanes, gfx9) that update the same address.
 */

// Used for innerbonds
struct WaveSegment {
  int lane_;
  int end_;    /**< first lane after the segment of this lane */
  bool head_;  /**< true for the first lane of the segment */

  __device__ inline explicit WaveSegment(const void* key) {
    lane_ = __lane_id();
    const unsigned long long active = __ballot(1);
    const unsigned long long k = reinterpret_cast<unsigned long long>(key);
    const unsigned long long kprev = __shfl_up(k, 1);
    const bool prev_active = lane_ > 0 && ((active >> (lane_ - 1)) & 1ULL);
    head_ = !prev_active || kprev != k;
    // segment boundaries: segment heads and inactive lanes
    const unsigned long long bounds = __ballot(head_) | ~active;
    const unsigned long long above = bounds & ~((2ULL << lane_) - 1ULL);  // lanes > lane_ (0 for lane 63)
    end_ = above ? __ffsll(static_cast<long long>(above)) - 1 : 64;
  }

  __device__ inline double sum(double v) const {
    for (int d = 1; __ballot(lane_ + d < end_) != 0; d <<= 1) {
      const double o = __shfl_down(v, d);
      if (lane_ + d < end_) {
        v += o;
      }
    }
    return v;
  }

  __device__ inline Vec3d sum(const Vec3d& v) const { return Vec3d{sum(v.x), sum(v.y), sum(v.z)}; }
};
#endif
}  // namespace exaDEM

/// Atomic add for double and Vec3d values (mirrors ONIKA_CU_ATOMIC_ADD).
#define EXADEM_CU_ATOMIC_ADD(x, a) ::exaDEM::atomic_add((x), (a))
/// Atomic add of a Vec3d aggregated over the warp lanes targeting the same address (see atomic_add_aggregated).
#define EXADEM_CU_ADD_AGGREGATED(x, a) ::exaDEM::atomic_add_aggregated((x), (a))

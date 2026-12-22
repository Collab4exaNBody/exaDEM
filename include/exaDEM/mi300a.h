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

// Optimizations specific to AMD Instinct GPUs: MI300A (gfx942), and MI250X (gfx90a) for the wavefront sums.
// On other targets (CPU, NVIDIA, other AMD GPUs) the macros below are empty.

#include <onika/cuda/cuda.h>
#include <onika/math/basic_types.h>
#include <exaDEM/basic_type.hpp>

namespace exaDEM {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
/**
 * @brief Segmented sum over the lanes of an AMD wavefront (64 lanes, gfx9) that update the same address.
 */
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

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx942__)
/**
 * @brief MI300A: the hardware hands blocks round-robin to the 6 XCDs (block b -> XCD b % 6), each having its own L2.
 * For a launch with one element per thread (onika::parallel_for, n elements), returns the element index i with its
 * block renumbered so that each XCD processes a range of consecutive blocks. Only the complete blocks are renumbered:
 * the last, incomplete block keeps its place (its threads beyond n are already skipped by the launcher).
 */
__device__ inline uint64_t xcd_contiguous_index(uint64_t i, uint64_t n) {
  constexpr unsigned int NXCD = 6;  // MI300A (MI300X: 8)
  const uint64_t bs = ONIKA_CU_BLOCK_SIZE;
  const uint64_t nfull = n / bs;  // complete blocks
  const uint64_t b = i / bs;
  if (b >= nfull) {
    return i;
  }
  const uint64_t xcd = b % NXCD, rank = b / NXCD, q = nfull / NXCD, r = nfull % NXCD;
  return (xcd * q + (xcd < r ? xcd : r) + rank) * bs + i % bs;  // the first r XCDs get q + 1 blocks
}
#endif
}  // namespace exaDEM

/// EXADEM_WAVE_SEGMENT_SUM(key, f, m, head): sums the Vec3d f and m over the wavefront lanes having the same key;
/// head is set to true on the first lane of each segment only (the lane that performs the atomic adds).
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
#define EXADEM_WAVE_SEGMENT_SUM(key, f, m, head) \
  {                                              \
    const ::exaDEM::WaveSegment _seg(key);       \
    f = _seg.sum(f);                             \
    m = _seg.sum(m);                             \
    head = _seg.head_;                           \
  }
#else
#define EXADEM_WAVE_SEGMENT_SUM(key, f, m, head)
#endif

/// EXADEM_XCD_REMAP_INDEX(i, n): renumbers per XCD the block of the element index i, out of n (MI300A).
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx942__)
#define EXADEM_XCD_REMAP_INDEX(i, n) i = ::exaDEM::xcd_contiguous_index(i, n)
#else
#define EXADEM_XCD_REMAP_INDEX(i, n)
#endif

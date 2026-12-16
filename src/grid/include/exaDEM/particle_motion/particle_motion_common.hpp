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

/*
 * Shared building blocks of the optimized particle motion operators
 * (move_particles_interaction_[opt|gpu] and migrate_cell_particles_interaction_[opt|gpu]).
 *
 * Design principles :
 * - one deterministic algorithm, executed either with OpenMP (CPU) or as GPU kernels (onika parallel_for /
 *   block_parallel_for with enable_gpu). Both executions produce exactly the same particle ordering.
 * - a cell's particle storage is resized at most once per operator call. Reallocations are expensive with managed
 *   memory (cudaMallocManaged + copy + cudaFree).
 * - in GPU mode, particle data is never touched by the host : when a cell storage must grow, new storage is
 *   allocated by the host, filled by a GPU kernel, then adopted by the cell.
 * - extra storage (per particle interaction history) lives in host memory (std::vector on most targets) and is
 *   processed on the host, cell-parallel, without locks.
 */

#include <onika/cuda/cuda.h>
#include <onika/cuda/cuda_context.h>
#include <onika/memory/allocator.h>
#include <onika/memory/alloc_strategy.h>
#include <onika/parallel/block_parallel_for.h>
#include <onika/parallel/parallel_for.h>
#include <onika/scg/operator.h>
#include <onika/log.h>

#include <exanb/core/domain.h>
#include <exanb/core/geometry.h>
#include <exanb/core/grid.h>
#include <exanb/core/grid_algorithm.h>
#include <exanb/extra_storage/dynamic_data_storage.hpp>
#include <exanb/extra_storage/extra_storage_info.hpp>
#include <exanb/extra_storage/migration_buffer.hpp>

#include <exaDEM/cub.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace exaDEM {
namespace particle_motion {
using namespace exanb;

template <class T>
using MMVector = onika::memory::CudaMMVector<T>;

using ESInfo = exanb::ExtraStorageInfo;
using ESUInt = exanb::ExtraStorageInfo::UIntType;

// move code of a particle that stays in its cell
static inline constexpr uint32_t PARTICLE_STAYS = std::numeric_limits<uint32_t>::max();

// true if this operator can launch GPU kernels (CUDA/HIP build with at least one device)
inline bool gpu_execution_available() {
  auto* ctx = onika::scg::OperatorNode::global_cuda_ctx();
  return ctx != nullptr && ctx->has_devices();
}

/*************************************************************************
 * Device friendly copy of the domain/grid geometry needed to locate particles
 *************************************************************************/
struct LocateParams {
  Vec3d dom_origin = {0., 0., 0.};
  Vec3d dom_extent = {0., 0., 0.};
  double dom_cell_size = 1.0;
  IJK dom_dims = {0, 0, 0};
  bool periodic[3] = {false, false, false};
  bool mirror_lo[3] = {false, false, false};
  bool mirror_hi[3] = {false, false, false};
  Vec3d grid_origin = {0., 0., 0.};
  double grid_cell_size = 1.0;
  IJK grid_offset = {0, 0, 0};
  IJK grid_dims = {0, 0, 0};
  ssize_t ghost_layers = 0;
  double eps2 = 0.0;
};

template <class GridT>
inline LocateParams make_locate_params(const Domain& domain, const GridT& grid) {
  LocateParams p;
  p.dom_origin = domain.origin();
  p.dom_extent = domain.extent();
  p.dom_cell_size = domain.cell_size();
  p.dom_dims = domain.grid_dimension();
  p.periodic[0] = domain.periodic_boundary_x();
  p.periodic[1] = domain.periodic_boundary_y();
  p.periodic[2] = domain.periodic_boundary_z();
  p.mirror_lo[0] = domain.mirror_x_min();
  p.mirror_lo[1] = domain.mirror_y_min();
  p.mirror_lo[2] = domain.mirror_z_min();
  p.mirror_hi[0] = domain.mirror_x_max();
  p.mirror_hi[1] = domain.mirror_y_max();
  p.mirror_hi[2] = domain.mirror_z_max();
  p.grid_origin = grid.origin();
  p.grid_cell_size = grid.cell_size();
  p.grid_offset = grid.offset();
  p.grid_dims = grid.dimension();
  p.ghost_layers = grid.ghost_layers();
  p.eps2 = grid.epsilon_cell_size2();
  return p;
}

ONIKA_HOST_DEVICE_FUNC inline ssize_t positive_mod(ssize_t i, ssize_t n) { return ((i % n) + n) % n; }

ONIKA_HOST_DEVICE_FUNC inline ssize_t floor_to_index(double x) { return static_cast<ssize_t>(floor(x)); }

// same as exanb::domain_periodic_location, usable on GPU : returns the absolute (domain) cell location of r,
// and applies the periodic wrapping to r.
ONIKA_HOST_DEVICE_FUNC inline IJK periodic_location(const LocateParams& p, Vec3d& r) {
  IJK loc = {floor_to_index((r.x - p.dom_origin.x) / p.dom_cell_size),
             floor_to_index((r.y - p.dom_origin.y) / p.dom_cell_size),
             floor_to_index((r.z - p.dom_origin.z) / p.dom_cell_size)};
  if ((loc.i < 0 || loc.i >= p.dom_dims.i) && p.periodic[0]) {
    const ssize_t old_i = loc.i;
    loc.i = positive_mod(loc.i, p.dom_dims.i);
    r.x += (loc.i - old_i) * p.dom_cell_size;
  }
  if ((loc.j < 0 || loc.j >= p.dom_dims.j) && p.periodic[1]) {
    const ssize_t old_j = loc.j;
    loc.j = positive_mod(loc.j, p.dom_dims.j);
    r.y += (loc.j - old_j) * p.dom_cell_size;
  }
  if ((loc.k < 0 || loc.k >= p.dom_dims.k) && p.periodic[2]) {
    const ssize_t old_k = loc.k;
    loc.k = positive_mod(loc.k, p.dom_dims.k);
    r.z += (loc.k - old_k) * p.dom_cell_size;
  }
  return loc;
}

ONIKA_HOST_DEVICE_FUNC inline bool grid_has_cell(const IJK& dims, const IJK& loc) {
  return loc.i >= 0 && loc.i < dims.i && loc.j >= 0 && loc.j < dims.j && loc.k >= 0 && loc.k < dims.k;
}

// cell (grid relative location) containing r in the local grid, without periodic wrapping
ONIKA_HOST_DEVICE_FUNC inline IJK locate_grid_cell(const LocateParams& p, const Vec3d& r) {
  return IJK{floor_to_index((r.x - p.grid_origin.x) / p.grid_cell_size) - p.grid_offset.i,
             floor_to_index((r.y - p.grid_origin.y) / p.grid_cell_size) - p.grid_offset.j,
             floor_to_index((r.z - p.grid_origin.z) / p.grid_cell_size) - p.grid_offset.k};
}

// mirror boundaries cannot be crossed. returns 0 if ok, otherwise (axis+1) for the low side, -(axis+1) for the high
// side
ONIKA_HOST_DEVICE_FUNC inline int check_mirror_crossing(const LocateParams& p, const Vec3d& r) {
  const double rc[3] = {r.x, r.y, r.z};
  const double lo[3] = {p.dom_origin.x, p.dom_origin.y, p.dom_origin.z};
  const double hi[3] = {p.dom_extent.x, p.dom_extent.y, p.dom_extent.z};
  for (int a = 0; a < 3; a++) {
    if (p.mirror_lo[a] && rc[a] < lo[a]) return a + 1;
    if (p.mirror_hi[a] && rc[a] > hi[a]) return -(a + 1);
  }
  return 0;
}

/*
 * Same decision as exanb::move_particles_across_cells.
 * Returns PARTICLE_STAYS, the destination cell index, or n_cells for a particle leaving the local grid (or entering a
 * ghost cell). r is wrapped according to periodic boundary conditions.
 */
ONIKA_HOST_DEVICE_FUNC inline uint32_t classify_particle(const LocateParams& p, const IJK& src_loc, Vec3d& r,
                                                         uint32_t n_cells) {
  const Vec3d ro = r;
  const IJK abs_loc = periodic_location(p, r);
  const IJK dst = {abs_loc.i - p.grid_offset.i, abs_loc.j - p.grid_offset.j, abs_loc.k - p.grid_offset.k};
  bool moves = (dst.i != src_loc.i) || (dst.j != src_loc.j) || (dst.k != src_loc.k);
  if (!moves) {
    const double cs = p.grid_cell_size;
    const AABB bounds = {
        Vec3d{p.grid_origin.x + (p.grid_offset.i + dst.i) * cs, p.grid_origin.y + (p.grid_offset.j + dst.j) * cs,
              p.grid_origin.z + (p.grid_offset.k + dst.k) * cs},
        Vec3d{p.grid_origin.x + (p.grid_offset.i + dst.i + 1) * cs,
              p.grid_origin.y + (p.grid_offset.j + dst.j + 1) * cs,
              p.grid_origin.z + (p.grid_offset.k + dst.k + 1) * cs}};
    moves = min_distance2_between(ro, bounds) >= p.eps2;
  }
  if (!moves) return PARTICLE_STAYS;
  if (grid_has_cell(p.grid_dims, dst) && !inside_grid_shell(p.grid_dims, 0, p.ghost_layers, dst)) {
    return static_cast<uint32_t>(grid_ijk_to_index(p.grid_dims, dst));
  }
  return n_cells;
}

// first error detected inside a kernel. count is incremented for each error, details are those of the first one.
struct KernelErrorInfo {
  unsigned long long count = 0;
  unsigned long long cell = 0;
  unsigned long long particle = 0;
  long long code = 0;
  double value = 0.0;
};

ONIKA_HOST_DEVICE_FUNC inline void report_kernel_error(KernelErrorInfo* e, size_t cell, size_t particle, long long code,
                                                       double value) {
  const unsigned long long previous = ONIKA_CU_ATOMIC_ADD(e->count, 1ull);
  if (previous == 0) {
    e->cell = cell;
    e->particle = particle;
    e->code = code;
    e->value = value;
  }
}

/*************************************************************************
 * Kernels (functors) shared by move and migrate operators
 *************************************************************************/

// copies the first count[b] particles of cell cell_idx[b] into the (freshly allocated) view b
template <class CellsT>
struct CopyCellsToViewsFunctor {
  CellsT m_cells = nullptr;
  CellsT m_views = nullptr;
  const uint32_t* m_cell_idx = nullptr;
  const uint32_t* m_count = nullptr;
  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t b) const {
    const uint32_t c = m_cell_idx[b];
    const uint32_t n = m_count[b];
    for (uint32_t j = ONIKA_CU_THREAD_IDX; j < n; j += ONIKA_CU_BLOCK_SIZE) {
      m_views[b].set_tuple(j, m_cells[c][j]);
    }
  }
};

// writes particle tuples from a contiguous buffer to their destination (cell,slot)
template <class CellsT, class TupleT>
struct ScatterTuplesFunctor {
  CellsT m_cells = nullptr;
  const TupleT* m_buffer = nullptr;
  const uint32_t* m_src = nullptr;  // index in m_buffer (identity if null)
  const uint32_t* m_cell = nullptr;
  const uint32_t* m_slot = nullptr;
  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t i) const {
    const uint64_t src = (m_src != nullptr) ? m_src[i] : i;
    m_cells[m_cell[i]].set_tuple(m_slot[i], m_buffer[src]);
  }
};

}  // namespace particle_motion
}  // namespace exaDEM

namespace onika {
namespace parallel {
template <class CellsT>
struct BlockParallelForFunctorTraits<exaDEM::particle_motion::CopyCellsToViewsFunctor<CellsT>> {
  static inline constexpr bool CudaCompatible = true;
};
template <class CellsT, class TupleT>
struct ParallelForFunctorTraits<exaDEM::particle_motion::ScatterTuplesFunctor<CellsT, TupleT>> {
  static inline constexpr bool CudaCompatible = true;
};
}  // namespace parallel
}  // namespace onika

namespace exaDEM {
namespace particle_motion {

/*************************************************************************
 * Cell storage resizing
 *************************************************************************/

struct CellResizeRequest {
  uint32_t cell = 0;      // cell index
  uint32_t keep = 0;      // number of leading particles whose content must be preserved
  uint32_t new_size = 0;  // final number of particles in the cell
};

template <class GridT>
struct CellResizeScratch {
  using CellParticles = typename GridT::CellParticles;
  MMVector<CellParticles> m_views;
  MMVector<uint32_t> m_view_cell;
  MMVector<uint32_t> m_view_count;
  std::vector<size_t> m_view_capacity;
  std::vector<uint32_t> m_view_new_size;
};

/*
 * Resizes each requested cell to new_size, preserving the first 'keep' particles. A cell storage is reallocated at most
 * once, with the capacity given by the regular allocation strategy. New storages are allocated by the host, preserved
 * particles are copied by one kernel for all cells (on GPU : particle data is never accessed by the host), then old
 * storages are released.
 */
template <class GridT>
inline void resize_cells_preserving_prefix(onika::scg::OperatorNode* op, GridT& grid,
                                           const std::vector<CellResizeRequest>& requests, bool use_gpu,
                                           CellResizeScratch<GridT>& scratch) {
  using CellParticles = typename GridT::CellParticles;
  using AllocStrategy = onika::memory::DefaultAllocationStrategy;
  auto* const cells = grid.cells();
  const auto& alloc = grid.cell_allocator();

  scratch.m_view_cell.clear();
  scratch.m_view_count.clear();
  scratch.m_view_capacity.clear();
  scratch.m_view_new_size.clear();

  for (const auto& rq : requests) {
    auto& cell = cells[rq.cell];
    const size_t capacity = cell.capacity();
    const size_t new_capacity = AllocStrategy::update_capacity(rq.new_size, capacity, CellParticles::chunksize());
    if (new_capacity == capacity || rq.new_size == 0) {
      cell.resize(rq.new_size, alloc);  // no reallocation, or storage release
    } else if (rq.keep == 0) {
      // nothing to preserve : new storage is adopted without any copy.
      // same capacity as a regular resize would give, so that the allocation strategy is unchanged
      void* storage = alloc.allocate(new_capacity);
      cell.unsafe_storage_free(alloc);
      cell.unsafe_reset();
      cell.unsafe_make_view(storage, new_capacity);
      cell.resize(rq.new_size, alloc);  // capacity is already adequate : no reallocation
      assert(cell.capacity() == new_capacity);
    } else {
      // preserved particles are copied into the new storage by a kernel (GPU, or OpenMP over cells)
      scratch.m_view_cell.push_back(rq.cell);
      scratch.m_view_count.push_back(rq.keep);
      scratch.m_view_capacity.push_back(new_capacity);
      scratch.m_view_new_size.push_back(rq.new_size);
    }
  }

  const size_t n_views = scratch.m_view_cell.size();
  if (n_views == 0) return;

  scratch.m_views.clear();
  scratch.m_views.resize(n_views);
  for (size_t k = 0; k < n_views; k++) {
    void* storage = alloc.allocate(scratch.m_view_capacity[k]);
    scratch.m_views[k].unsafe_make_view(storage, scratch.m_view_capacity[k]);
  }

  CopyCellsToViewsFunctor<CellParticles*> func = {cells, scratch.m_views.data(), scratch.m_view_cell.data(),
                                                  scratch.m_view_count.data()};
  onika::parallel::BlockParallelForOptions opts = {};
  opts.enable_gpu = use_gpu;
  onika::parallel::block_parallel_for(n_views, func, op->parallel_execution_context("pm_realloc_copy"), opts);

  for (size_t k = 0; k < n_views; k++) {
    auto& cell = cells[scratch.m_view_cell[k]];
    cell.unsafe_storage_free(alloc);
    cell.unsafe_reset();
    cell = std::move(scratch.m_views[k]);            // adopts new storage (size == capacity at this point)
    cell.resize(scratch.m_view_new_size[k], alloc);  // capacity is already adequate : no reallocation
    assert(cell.capacity() == scratch.m_view_capacity[k]);
  }
  scratch.m_views.clear();
}

/*************************************************************************
 * Small host helpers
 *************************************************************************/

// exclusive prefix sum (in and out may be the same array), returns total
template <class InT, class OutT>
inline OutT exclusive_scan_host(const InT* in, OutT* out, size_t n) {
  OutT acc = 0;
  for (size_t i = 0; i < n; i++) {
    const OutT value = static_cast<OutT>(in[i]);
    out[i] = acc;
    acc += value;
  }
  return acc;
}

// view on the extra storage data of a particle
template <class ItemType>
struct ESParticleRef {
  const ItemType* items = nullptr;
  ESUInt size = 0;
  uint64_t pid = 0;
};

// returns the extra storage data of particle p in cell storage es (empty if extra storage is not consistent)
template <class ItemType>
inline ESParticleRef<ItemType> es_particle(const CellExtraDynamicDataStorageT<ItemType>& es, size_t p) {
  if (p >= es.m_info.size()) return {};
  const auto& info = es.m_info[p];
  if (info.offset + info.size > es.m_data.size()) return {nullptr, 0, info.pid};
  return {es.m_data.data() + info.offset, info.size, info.pid};
}

// fills an 'outside the box' extra storage buffer with the given particles' data, in order
template <class ItemType, class GetRefFuncT>
inline void build_otb_extra_storage(ExtraDynamicDataStorageCellMoveBufferT<ItemType>& bes, size_t n_particles,
                                    GetRefFuncT get_ref) {
  constexpr size_t header_bytes = 2 * sizeof(ESUInt);
  size_t n_items = 0;
  for (size_t i = 0; i < n_particles; i++) n_items += get_ref(i).size;
  bes.m_indirection.resize(n_particles);
  std::iota(bes.m_indirection.begin(), bes.m_indirection.end(), size_t(0));
  bes.m_data.resize(header_bytes + n_particles * sizeof(ESInfo) + n_items * sizeof(ItemType));
  ESUInt* header = reinterpret_cast<ESUInt*>(bes.m_data.data());
  header[0] = n_particles;
  header[1] = n_items;
  ESInfo* infos = reinterpret_cast<ESInfo*>(bes.m_data.data() + header_bytes);
  ItemType* items = reinterpret_cast<ItemType*>(bes.m_data.data() + header_bytes + n_particles * sizeof(ESInfo));
  ESUInt offset = 0;
  for (size_t i = 0; i < n_particles; i++) {
    const auto ref = get_ref(i);
    infos[i] = ESInfo{offset, ref.size, ref.pid};
    std::copy(ref.items, ref.items + ref.size, items + offset);
    offset += ref.size;
  }
}

// copies vector content (with std::vector-like containers), reusing destination capacity
template <class VecT, class T>
inline void assign_range(VecT& v, const T* begin, size_t n) {
  v.resize(n);
  if (n > 0) std::copy(begin, begin + n, v.data());
}

}  // namespace particle_motion
}  // namespace exaDEM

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

#include <mpi.h>
#include <climits>

#include <exaDEM/particle_motion/particle_motion_common.hpp>
#include <exanb/grid_cell_particles/cell_particle_update_functor.h>
#include <exanb/grid_cell_particles/grid_cell_values.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>
#include <onika/math/basic_types_stream.h>

namespace exaDEM {
namespace particle_motion {

// destination block of a processor, gathered from all processors
struct alignas(8) MigrateBlockInfo {
  GridBlock m_block = {};
  int32_t m_changed = 0;
  int32_t m_has_es_data = 0;
};

inline bool block_contains(const GridBlock& b, const IJK& loc) {
  return loc.i >= b.start.i && loc.i < b.end.i && loc.j >= b.start.j && loc.j < b.end.j && loc.k >= b.start.k &&
         loc.k < b.end.k;
}

// calls func(abs_loc) for each cell of block b, in a fixed order
template <class FuncT>
inline void for_each_block_cell(const GridBlock& b, FuncT&& func) {
  for (ssize_t k = b.start.k; k < b.end.k; k++) {
    for (ssize_t j = b.start.j; j < b.end.j; j++) {
      for (ssize_t i = b.start.i; i < b.end.i; i++) {
        func(IJK{i, j, k});
      }
    }
  }
}

// frees cell storage whatever its state (an empty cell may still own storage)
template <class CellT, class AllocT>
inline void release_cell_storage(CellT& cell, const AllocT& alloc) {
  cell.unsafe_storage_free(alloc);
  cell.unsafe_reset();
}

// empties a cell but keeps its storage (size 0, same capacity), so that the next resize (the ghost update) reuses it
// instead of freeing and reallocating it : with managed memory, each cudaFree synchronizes the device.
template <class CellT, class AllocT>
inline void empty_cell_keep_storage(CellT& cell, const AllocT& alloc) {
  if (cell.size() == 0 || cell.storage_ptr() == nullptr) return;
  CellT empty_view;
  empty_view.unsafe_make_view(cell.storage_ptr(), 0);  // valid pointers, no element
  cell.copy_from(empty_view, alloc);                   // sets size to 0, keeps capacity, copies nothing
  empty_view.unsafe_reset();
}

inline int checked_mpi_count(uint64_t n) {
  if (n > static_cast<uint64_t>(INT_MAX)) {
    onika::fatal_error() << "migrate_cell_particles_interaction (opt/gpu): message too large (" << n << " elements)"
                         << std::endl;
  }
  return static_cast<int>(n);
}

/*
 * Kernel : one block per cell to send, copies the cell's particles into the contiguous send buffer
 */
template <class CellsT, class TupleT>
struct PackCellsFunctor {
  CellsT m_cells = nullptr;
  const uint32_t* m_cell_idx = nullptr;
  const uint64_t* m_base = nullptr;
  const uint32_t* m_count = nullptr;
  TupleT* m_buffer = nullptr;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t b) const {
    const uint32_t c = m_cell_idx[b];
    const uint32_t n = m_count[b];
    TupleT* __restrict__ out = m_buffer + m_base[b];
    for (uint32_t j = ONIKA_CU_THREAD_IDX; j < n; j += ONIKA_CU_BLOCK_SIZE) {
      out[j] = m_cells[c][j];
    }
  }
};

/*
 * Kernel : computes the destination cell of each incoming particle in the local grid. Particles located outside of the
 * grid or in a ghost cell are reported as errors.
 */
template <class TupleT>
struct LocateIncomingFunctor {
  const TupleT* m_particles = nullptr;
  LocateParams m_params = {};
  uint32_t* m_cell = nullptr;
  KernelErrorInfo* m_error = nullptr;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t i) const {
    const TupleT& t = m_particles[i];
    const Vec3d r = {t[::exanb::field::rx], t[::exanb::field::ry], t[::exanb::field::rz]};
    const IJK loc = locate_grid_cell(m_params, r);
    if (!grid_has_cell(m_params.grid_dims, loc) ||
        inside_grid_shell(m_params.grid_dims, 0, m_params.ghost_layers, loc)) {
      m_cell[i] = PARTICLE_STAYS;
      report_kernel_error(m_error, i, 0, 0, r.x);
    } else {
      m_cell[i] = static_cast<uint32_t>(grid_ijk_to_index(m_params.grid_dims, loc));
    }
  }
};

}  // namespace particle_motion
}  // namespace exaDEM

namespace onika {
namespace parallel {
template <class CellsT, class TupleT>
struct BlockParallelForFunctorTraits<exaDEM::particle_motion::PackCellsFunctor<CellsT, TupleT>> {
  static inline constexpr bool CudaCompatible = true;
};
template <class TupleT>
struct ParallelForFunctorTraits<exaDEM::particle_motion::LocateIncomingFunctor<TupleT>> {
  static inline constexpr bool CudaCompatible = true;
};
}  // namespace parallel
}  // namespace onika

namespace exaDEM {
namespace particle_motion {

template <class GridT, class ItemType>
struct MigrateParticlesOptScratch {
  using CellParticles = typename GridT::CellParticles;
  using ParticleTuple = typename CellParticles::TupleValueType;
  using CellES = CellExtraDynamicDataStorageT<ItemType>;
  using CellValueT = typename GridCellValues::GridCellValueType;
  // arrays accessed by kernels
  MMVector<ParticleTuple> m_send;
  MMVector<uint32_t> m_send_cell;
  MMVector<uint64_t> m_send_cell_base;
  MMVector<uint32_t> m_send_cell_count;
  MMVector<ParticleTuple> m_recv;
  MMVector<uint32_t> m_in_cell;
  MMVector<uint32_t> m_in_src;
  MMVector<uint32_t> m_in_dst_cell;
  MMVector<uint32_t> m_in_slot;
  MMVector<KernelErrorInfo> m_error;
  CellResizeScratch<GridT> m_resize;
  // host only arrays
  std::vector<MigrateBlockInfo> m_blocks;
  std::vector<uint64_t> m_send_cell_begin;  // per partner, range in m_send_cell
  std::vector<int> m_otb_dest;
  std::vector<uint64_t> m_otb_begin;  // per partner, range in m_otb_order
  std::vector<uint32_t> m_otb_order;  // indices of particles outside the grid, grouped by destination
  std::vector<uint64_t> m_send_begin;
  std::vector<uint64_t> m_send_otb_base;
  std::vector<uint64_t> m_recv_begin;
  std::vector<uint64_t> m_send_count;  // 3 values per partner : particles, extra storage items, cell values
  std::vector<uint64_t> m_recv_count;
  std::vector<uint64_t> m_cell_item_count;
  std::vector<uint64_t> m_send_item_begin;
  std::vector<uint64_t> m_recv_item_begin;
  std::vector<ESInfo> m_send_infos;
  std::vector<ESInfo> m_recv_infos;
  std::vector<ItemType> m_send_items;
  std::vector<ItemType> m_recv_items;
  std::vector<uint64_t> m_send_value_begin;
  std::vector<uint64_t> m_recv_value_begin;
  std::vector<CellValueT> m_send_values;
  std::vector<CellValueT> m_recv_values;
  std::vector<CellValueT> m_old_values;
  std::vector<std::pair<size_t, size_t>> m_kept;  // (old cell index, new cell index) of cells staying local
  std::vector<CellParticles> m_kept_cells;
  std::vector<CellES> m_kept_es;
  std::vector<uint32_t> m_n_in;
  std::vector<uint64_t> m_in_begin;
  std::vector<uint32_t> m_keep;
  std::vector<uint32_t> m_in_cells;
  std::vector<CellResizeRequest> m_resize_requests;
  std::vector<MPI_Request> m_requests;
};

/*
 * Optimized replacement of exanb::MigrateCellParticlesES (migrate_cell_particles_interaction), CPU (OpenMP) or GPU
 * execution. Slots are compatible with the original operator (performance tuning slots of the original are not used).
 */
template <class GridT, class ItemType, bool UseGPU, class MergeOpT = exanb::UpdateValueAdd>
class MigrateCellParticlesESOpt : public onika::scg::OperatorNode {
  using CellParticles = typename GridT::CellParticles;
  using ParticleTuple = typename CellParticles::TupleValueType;
  using ParticleBuffer = std::vector<ParticleTuple>;
  using GridES = GridExtraDynamicDataStorageT<ItemType>;
  using CellES = CellExtraDynamicDataStorageT<ItemType>;
  using OTBES = ExtraDynamicDataStorageCellMoveBufferT<ItemType>;
  using CellValueT = typename GridCellValues::GridCellValueType;
  using Scratch = MigrateParticlesOptScratch<GridT, ItemType>;

  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(long, mpi_tag, INPUT, 0);
  ADD_SLOT(MergeOpT, merge_func, INPUT, MergeOpT{});
  ADD_SLOT(GridBlock, lb_block, INPUT, REQUIRED);
  ADD_SLOT(double, ghost_dist, INPUT, REQUIRED);
  ADD_SLOT(Domain, domain, INPUT, REQUIRED);
  ADD_SLOT(GridT, grid, INPUT_OUTPUT);
  ADD_SLOT(ParticleBuffer, otb_particles, INPUT_OUTPUT, DocString{"Particles outside of local processor's grid"});
  ADD_SLOT(bool, force_lb_change, INPUT, false,
           DocString{"Force particle packing/unpacking to and from send buffers even if a load balancing has not been "
                     "triggered"});
  ADD_SLOT(GridCellValues, grid_cell_values, INPUT_OUTPUT, OPTIONAL);
  ADD_SLOT(GridES, ges, INPUT_OUTPUT, DocString{"Per particle extra storage (interaction history)"});
  ADD_SLOT(OTBES, bes, INPUT_OUTPUT, OTBES{}, DocString{"Extra storage of particles outside of the local grid"});
  ADD_SLOT(bool, keep_ghost_storage, INPUT, true,
           DocString{
               "When partitioning is unchanged, ghost cells are emptied but keep their storage, reused by the next "
               "ghost update (avoids a free and an allocation per ghost cell)"});
  ADD_SLOT(Scratch, migrate_particles_opt_scratch, PRIVATE);

 public:
  inline std::string documentation() const override final {
    return R"EOF(
Same as migrate_cell_particles_interaction, optimized implementation :
1. repartitions particles (and their extra storage) across mpi processes, as described by lb_block,
2. inserts particles that left their local grid (otb_particles) into their new cell, on their new owner,
3. ghost cells are always empty after this operator.
Optimizations :
- cells staying on the same processor after a load balancing are not copied (storage is kept),
- one message per partner and data type, one reallocation per cell at most,
- ghost cells keep their storage when partitioning is unchanged (keep_ghost_storage),
- deterministic result (independent of thread count and message arrival order), same algorithm on CPU and GPU,
- _gpu variant : particle data is packed, located and inserted by GPU kernels.
)EOF";
  }

  inline void execute() override final {
    const bool use_gpu = UseGPU && gpu_execution_available();
    MPI_Comm comm = *mpi;
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);
    const int tag = static_cast<int>(*mpi_tag);

    GridT& g = *grid;
    const Domain& dom = *domain;
    ParticleBuffer& otb = *otb_particles;
    OTBES& otb_es = *bes;
    Scratch& s = *migrate_particles_opt_scratch;
    auto& es_cells = ges->m_data;
    const auto& alloc = g.cell_allocator();
    const double max_nbh_dist = *ghost_dist;

    // ---------- 1. periodic wrap of particles outside the local grid ----------
    const size_t n_otb = otb.size();
    {
      const LocateParams lp = make_locate_params(dom, g);
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < n_otb; i++) {
        Vec3d r = {otb[i][field::rx], otb[i][field::ry], otb[i][field::rz]};
        periodic_location(lp, r);
        otb[i][field::rx] = r.x;
        otb[i][field::ry] = r.y;
        otb[i][field::rz] = r.z;
      }
    }

    // ---------- 2. source and destination grid blocks ----------
    const double cell_size = g.cell_size();
    const Vec3d origin = g.origin();
    const ssize_t in_gl = g.ghost_layers();
    const ssize_t out_gl = static_cast<ssize_t>(std::ceil(max_nbh_dist / cell_size));
    const GridBlock in_block_ghosts = g.block();
    const IJK in_dims = g.dimension();
    const size_t n_cells_in = g.number_of_cells();
    const GridBlock in_block = enlarge_block(in_block_ghosts, -in_gl);
    const GridBlock out_block = *lb_block;
    const GridBlock out_block_ghosts = enlarge_block(out_block, out_gl);
    CellParticles* cells = g.cells();

    const bool local_es_valid = (es_cells.size() == n_cells_in);
    bool local_es_data = (otb_es.number_of_particles() > 0);
    if (local_es_valid) {
      for (size_t c = 0; c < n_cells_in && !local_es_data; c++) {
        local_es_data = !es_cells[c].m_info.empty();
      }
    }

    MigrateBlockInfo my_info;
    my_info.m_block = out_block;
    my_info.m_changed =
        (in_block != out_block) || (in_gl != out_gl) || *force_lb_change || (max_nbh_dist != g.max_neighbor_distance());
    my_info.m_has_es_data = local_es_data;
    s.m_blocks.assign(nprocs, MigrateBlockInfo{});
    MPI_Allgather(&my_info, sizeof(MigrateBlockInfo), MPI_BYTE, s.m_blocks.data(), sizeof(MigrateBlockInfo), MPI_BYTE,
                  comm);
    bool lb_changed = false;
    bool es_active = false;
    for (const auto& b : s.m_blocks) {
      lb_changed = lb_changed || (b.m_changed != 0);
      es_active = es_active || (b.m_has_es_data != 0);
    }

    // ---------- 3. send plan ----------
    // 3.a whole cells sent to other processors (only when partitioning changed)
    s.m_send_cell.clear();
    s.m_send_cell_begin.assign(nprocs + 1, 0);
    for (int p = 0; p < nprocs; p++) {
      s.m_send_cell_begin[p] = s.m_send_cell.size();
      if (!lb_changed || p == rank) continue;
      const GridBlock ib = intersection(s.m_blocks[p].m_block, in_block);
      if (::exanb::is_empty(ib)) continue;
      for_each_block_cell(ib, [&](const IJK& abs_loc) {
        s.m_send_cell.push_back(static_cast<uint32_t>(grid_ijk_to_index(in_dims, abs_loc - in_block_ghosts.start)));
      });
    }
    s.m_send_cell_begin[nprocs] = s.m_send_cell.size();
    const size_t n_send_cells = s.m_send_cell.size();

    // 3.b destination of particles outside the local grid : processor whose block contains the particle's cell
    s.m_otb_dest.resize(n_otb);
    size_t n_otb_lost = 0;
    {
      int last = -1;
      for (size_t i = 0; i < n_otb; i++) {
        const IJK abs_loc = {floor_to_index((otb[i][field::rx] - origin.x) / cell_size),
                             floor_to_index((otb[i][field::ry] - origin.y) / cell_size),
                             floor_to_index((otb[i][field::rz] - origin.z) / cell_size)};
        int dest = -1;
        if (last >= 0 && block_contains(s.m_blocks[last].m_block, abs_loc)) {
          dest = last;
        } else {
          for (int p = 0; p < nprocs && dest < 0; p++) {
            if (block_contains(s.m_blocks[p].m_block, abs_loc)) dest = p;
          }
        }
        if (dest >= 0) {
          last = dest;
        } else {
          ++n_otb_lost;
        }
        s.m_otb_dest[i] = dest;
      }
    }
    // particles outside the grid, grouped by destination (stable)
    s.m_otb_begin.assign(nprocs + 1, 0);
    for (size_t i = 0; i < n_otb; i++) {
      if (s.m_otb_dest[i] >= 0) ++s.m_otb_begin[s.m_otb_dest[i] + 1];
    }
    for (int p = 0; p < nprocs; p++) s.m_otb_begin[p + 1] += s.m_otb_begin[p];
    s.m_otb_order.resize(s.m_otb_begin[nprocs]);
    {
      std::vector<uint64_t> cursor(s.m_otb_begin.begin(), s.m_otb_begin.end() - 1);
      for (size_t i = 0; i < n_otb; i++) {
        if (s.m_otb_dest[i] >= 0) s.m_otb_order[cursor[s.m_otb_dest[i]]++] = i;
      }
    }

    // 3.c send buffer layout : for each partner, [whole cells][particles outside the grid]
    s.m_send_cell_base.resize(n_send_cells);
    s.m_send_cell_count.resize(n_send_cells);
    s.m_send_begin.assign(nprocs + 1, 0);
    s.m_send_otb_base.assign(nprocs, 0);
    uint64_t n_send = 0;
    uint64_t n_send_cell_particles = 0;
    for (int p = 0; p < nprocs; p++) {
      s.m_send_begin[p] = n_send;
      if (p == rank) continue;
      for (uint64_t b = s.m_send_cell_begin[p]; b < s.m_send_cell_begin[p + 1]; b++) {
        s.m_send_cell_base[b] = n_send;
        s.m_send_cell_count[b] = cells[s.m_send_cell[b]].size();
        n_send += s.m_send_cell_count[b];
        n_send_cell_particles += s.m_send_cell_count[b];
      }
      s.m_send_otb_base[p] = n_send;
      n_send += s.m_otb_begin[p + 1] - s.m_otb_begin[p];
    }
    s.m_send_begin[nprocs] = n_send;
    const uint64_t n_self = s.m_otb_begin[rank + 1] - s.m_otb_begin[rank];

    // ---------- 4. pack data to send ----------
    // 4.a particles of whole cells (kernel)
    if (s.m_send.size() < n_send) {
      s.m_send.resize(n_send);  // grow only : avoids host side initialization of managed memory at each call
    }
    if (n_send_cells > 0) {
      PackCellsFunctor<CellParticles*, ParticleTuple> func = {cells, s.m_send_cell.data(), s.m_send_cell_base.data(),
                                                              s.m_send_cell_count.data(), s.m_send.data()};
      onika::parallel::BlockParallelForOptions opts = {};
      opts.enable_gpu = use_gpu;
      onika::parallel::block_parallel_for(n_send_cells, func, parallel_execution_context("migrate_pack"), opts);
    }
    // 4.b particles outside the grid (host)
    for (int p = 0; p < nprocs; p++) {
      if (p == rank) continue;
      for (uint64_t q = s.m_otb_begin[p]; q < s.m_otb_begin[p + 1]; q++) {
        s.m_send[s.m_send_otb_base[p] + (q - s.m_otb_begin[p])] = otb[s.m_otb_order[q]];
      }
    }

    // extra storage of a particle in the local grid (before reconfiguration), or outside the grid
    auto cell_es_ref = [&](size_t c, size_t p) -> ESParticleRef<ItemType> {
      if (local_es_valid) {
        const CellES& es = es_cells[c];
        if (p < es.m_info.size()) return es_particle(es, p);
      }
      uint64_t pid = 0;
      if constexpr (CellParticles::has_field(::exanb::field::id)) pid = cells[c][::exanb::field::id][p];
      return {nullptr, 0, pid};
    };
    const size_t n_otb_es = otb_es.number_of_particles();
    auto otb_es_ref = [&](size_t i) -> ESParticleRef<ItemType> {
      if (i < n_otb_es) {
        const auto& info = otb_es.get_info(i);
        return {otb_es.particle_data_range(i).first, info.size, info.pid};
      }
      uint64_t pid = 0;
      if constexpr (CellParticles::has_field(::exanb::field::id)) pid = otb[i][::exanb::field::id];
      return {nullptr, 0, pid};
    };

    // 4.c extra storage (host) : for each partner, one info per particle (same order) and a stream of items
    s.m_send_item_begin.assign(nprocs + 1, 0);
    if (es_active) {
      s.m_cell_item_count.resize(n_send_cells);
#pragma omp parallel for schedule(dynamic, 16)
      for (size_t b = 0; b < n_send_cells; b++) {
        uint64_t n_items = 0;
        for (uint32_t j = 0; j < s.m_send_cell_count[b]; j++) n_items += cell_es_ref(s.m_send_cell[b], j).size;
        s.m_cell_item_count[b] = n_items;
      }
      // item offsets : absolute position in the send buffer, and relative to each partner's stream
      std::vector<uint64_t> cell_item_base(n_send_cells);
      std::vector<uint64_t> cell_item_rel(n_send_cells);
      std::vector<uint64_t> otb_item_base(nprocs, 0);
      uint64_t total_items = 0;
      for (int p = 0; p < nprocs; p++) {
        s.m_send_item_begin[p] = total_items;
        if (p == rank) continue;
        for (uint64_t b = s.m_send_cell_begin[p]; b < s.m_send_cell_begin[p + 1]; b++) {
          cell_item_base[b] = total_items;
          cell_item_rel[b] = total_items - s.m_send_item_begin[p];
          total_items += s.m_cell_item_count[b];
        }
        otb_item_base[p] = total_items;
        for (uint64_t q = s.m_otb_begin[p]; q < s.m_otb_begin[p + 1]; q++) {
          total_items += otb_es_ref(s.m_otb_order[q]).size;
        }
      }
      s.m_send_item_begin[nprocs] = total_items;
      s.m_send_infos.resize(n_send);
      s.m_send_items.resize(total_items);
#pragma omp parallel for schedule(dynamic, 16)
      for (size_t b = 0; b < n_send_cells; b++) {
        uint64_t item = cell_item_base[b];
        uint64_t rel = cell_item_rel[b];
        for (uint32_t j = 0; j < s.m_send_cell_count[b]; j++) {
          const auto ref = cell_es_ref(s.m_send_cell[b], j);
          s.m_send_infos[s.m_send_cell_base[b] + j] = ESInfo{rel, ref.size, ref.pid};
          if (ref.size > 0) std::copy(ref.items, ref.items + ref.size, s.m_send_items.data() + item);
          item += ref.size;
          rel += ref.size;
        }
      }
      for (int p = 0; p < nprocs; p++) {
        if (p == rank) continue;
        const uint64_t item_begin = s.m_send_item_begin[p];
        uint64_t item = otb_item_base[p];
        for (uint64_t q = s.m_otb_begin[p]; q < s.m_otb_begin[p + 1]; q++) {
          const auto ref = otb_es_ref(s.m_otb_order[q]);
          s.m_send_infos[s.m_send_otb_base[p] + (q - s.m_otb_begin[p])] = ESInfo{item - item_begin, ref.size, ref.pid};
          if (ref.size > 0) std::copy(ref.items, ref.items + ref.size, s.m_send_items.data() + item);
          item += ref.size;
        }
      }
    }

    // 4.d per cell values (only when partitioning changed) : i,j,k followed by cell values
    const bool migrate_cell_values = lb_changed && grid_cell_values.has_value() && grid_cell_values->components() > 0;
    const size_t n_comp = migrate_cell_values ? grid_cell_values->components() : 0;
    s.m_send_value_begin.assign(nprocs + 1, 0);
    s.m_send_values.clear();
    if (migrate_cell_values) {
      if (grid_cell_values->data().size() != n_cells_in * n_comp) {
        onika::fatal_error() << name() << ": grid_cell_values size mismatch" << std::endl;
      }
      const CellValueT* values = grid_cell_values->data().data();
      for (int p = 0; p < nprocs; p++) {
        s.m_send_value_begin[p] = s.m_send_values.size();
        if (p == rank) continue;
        for (uint64_t b = s.m_send_cell_begin[p]; b < s.m_send_cell_begin[p + 1]; b++) {
          const size_t c = s.m_send_cell[b];
          const IJK abs_loc = grid_index_to_ijk(in_dims, c) + in_block_ghosts.start;
          s.m_send_values.push_back(static_cast<CellValueT>(abs_loc.i));
          s.m_send_values.push_back(static_cast<CellValueT>(abs_loc.j));
          s.m_send_values.push_back(static_cast<CellValueT>(abs_loc.k));
          for (size_t k = 0; k < n_comp; k++) s.m_send_values.push_back(values[c * n_comp + k]);
        }
      }
      s.m_send_value_begin[nprocs] = s.m_send_values.size();
    }

    // ---------- 5. exchange of message sizes ----------
    s.m_send_count.assign(3 * nprocs, 0);
    for (int p = 0; p < nprocs; p++) {
      if (p == rank) continue;
      s.m_send_count[3 * p + 0] = s.m_send_begin[p + 1] - s.m_send_begin[p];
      s.m_send_count[3 * p + 1] = s.m_send_item_begin[p + 1] - s.m_send_item_begin[p];
      s.m_send_count[3 * p + 2] = s.m_send_value_begin[p + 1] - s.m_send_value_begin[p];
    }
    s.m_recv_count.assign(3 * nprocs, 0);
    MPI_Alltoall(s.m_send_count.data(), 3, MPI_UINT64_T, s.m_recv_count.data(), 3, MPI_UINT64_T, comm);

    // receive layout, ordered by source rank. own particles (outside the grid but inside the local block) are
    // inserted at position 'rank' : insertion order does not depend on message arrival order.
    s.m_recv_begin.assign(nprocs + 1, 0);
    s.m_recv_item_begin.assign(nprocs + 1, 0);
    s.m_recv_value_begin.assign(nprocs + 1, 0);
    for (int p = 0; p < nprocs; p++) {
      const bool self = (p == rank);
      s.m_recv_begin[p + 1] = s.m_recv_begin[p] + (self ? n_self : s.m_recv_count[3 * p + 0]);
      s.m_recv_item_begin[p + 1] = s.m_recv_item_begin[p] + (self ? 0 : s.m_recv_count[3 * p + 1]);
      s.m_recv_value_begin[p + 1] = s.m_recv_value_begin[p] + (self ? 0 : s.m_recv_count[3 * p + 2]);
    }
    const uint64_t n_in = s.m_recv_begin[nprocs];
    if (n_in >= std::numeric_limits<uint32_t>::max()) {
      onika::fatal_error() << name() << ": too many incoming particles (" << n_in << ")" << std::endl;
    }
    if (s.m_recv.size() < n_in) {
      s.m_recv.resize(n_in);
    }
    if (es_active) {
      s.m_recv_infos.resize(n_in);
      s.m_recv_items.resize(s.m_recv_item_begin[nprocs]);
    }
    s.m_recv_values.resize(s.m_recv_value_begin[nprocs]);

    // ---------- 6. communications ----------
    MPI_Datatype particle_type = MPI_DATATYPE_NULL, info_type = MPI_DATATYPE_NULL, item_type = MPI_DATATYPE_NULL;
    MPI_Type_contiguous(sizeof(ParticleTuple), MPI_BYTE, &particle_type);
    MPI_Type_commit(&particle_type);
    MPI_Type_contiguous(sizeof(ESInfo), MPI_BYTE, &info_type);
    MPI_Type_commit(&info_type);
    MPI_Type_contiguous(sizeof(ItemType), MPI_BYTE, &item_type);
    MPI_Type_commit(&item_type);
    const MPI_Datatype value_type = (sizeof(CellValueT) == sizeof(double)) ? MPI_DOUBLE : MPI_FLOAT;
    static_assert(sizeof(CellValueT) == sizeof(double) || sizeof(CellValueT) == sizeof(float));
    s.m_requests.clear();
    auto post_recv = [&](void* ptr, uint64_t n, MPI_Datatype t, int src, int msg_tag) {
      if (n == 0) return;
      s.m_requests.emplace_back();
      MPI_Irecv(ptr, checked_mpi_count(n), t, src, msg_tag, comm, &s.m_requests.back());
    };
    auto post_send = [&](const void* ptr, uint64_t n, MPI_Datatype t, int dst, int msg_tag) {
      if (n == 0) return;
      s.m_requests.emplace_back();
      MPI_Isend(ptr, checked_mpi_count(n), t, dst, msg_tag, comm, &s.m_requests.back());
    };
    s.m_requests.reserve(8 * nprocs);
    for (int p = 0; p < nprocs; p++) {
      if (p == rank) continue;
      const uint64_t np = s.m_recv_count[3 * p];
      post_recv(s.m_recv.data() + s.m_recv_begin[p], np, particle_type, p, tag);
      if (es_active) {
        post_recv(s.m_recv_infos.data() + s.m_recv_begin[p], np, info_type, p, tag + 1);
        post_recv(s.m_recv_items.data() + s.m_recv_item_begin[p], s.m_recv_count[3 * p + 1], item_type, p, tag + 2);
      }
      post_recv(s.m_recv_values.data() + s.m_recv_value_begin[p], s.m_recv_count[3 * p + 2], value_type, p, tag + 3);
    }
    for (int p = 0; p < nprocs; p++) {
      if (p == rank) continue;
      const uint64_t np = s.m_send_count[3 * p];
      post_send(s.m_send.data() + s.m_send_begin[p], np, particle_type, p, tag);
      if (es_active) {
        post_send(s.m_send_infos.data() + s.m_send_begin[p], np, info_type, p, tag + 1);
        post_send(s.m_send_items.data() + s.m_send_item_begin[p], s.m_send_count[3 * p + 1], item_type, p, tag + 2);
      }
      post_send(s.m_send_values.data() + s.m_send_value_begin[p], s.m_send_count[3 * p + 2], value_type, p, tag + 3);
    }

    // ---------- 7. local grid update, overlapped with communications ----------
    size_t n_lost_particles = 0;
    if (lb_changed) {
      const IJK dom_dims = dom.grid_dimension();
      if (out_block.start.i < 0 || out_block.start.j < 0 || out_block.start.k < 0 || out_block.end.i > dom_dims.i ||
          out_block.end.j > dom_dims.j || out_block.end.k > dom_dims.k) {
        onika::fatal_error() << "out_block doesn't fit in domain : " << out_block << std::endl;
      }
      const IJK out_dims = dimension(out_block_ghosts);
      // cells staying on this processor : their storage is kept (no copy)
      s.m_kept.clear();
      const GridBlock kept_block = intersection(out_block, in_block);
      if (!::exanb::is_empty(kept_block)) {
        for_each_block_cell(kept_block, [&](const IJK& abs_loc) {
          s.m_kept.push_back({grid_ijk_to_index(in_dims, abs_loc - in_block_ghosts.start),
                              grid_ijk_to_index(out_dims, abs_loc - out_block_ghosts.start)});
        });
      }
      const size_t n_kept = s.m_kept.size();
      s.m_kept_cells.resize(n_kept);
      for (size_t k = 0; k < n_kept; k++) s.m_kept_cells[k] = std::move(cells[s.m_kept[k].first]);
      if (local_es_valid) {
        s.m_kept_es.resize(n_kept);
        for (size_t k = 0; k < n_kept; k++) s.m_kept_es[k] = std::move(es_cells[s.m_kept[k].first]);
      }
      // per cell values of kept cells
      if (migrate_cell_values) {
        const auto& v = grid_cell_values->data();
        s.m_old_values.assign(v.begin(), v.end());
      }
      // all other cells (sent, lost or ghost cells) are released. inner particles still in the grid at this point
      // were either sent (whole cells) or are lost (cell outside of every destination block)
      size_t n_remaining_inner = 0;
      for (size_t c = 0; c < n_cells_in; c++) {
        if (!inside_grid_shell(in_dims, 0, in_gl, grid_index_to_ijk(in_dims, c))) n_remaining_inner += cells[c].size();
        release_cell_storage(cells[c], alloc);
      }
      n_lost_particles = n_remaining_inner - std::min<size_t>(n_remaining_inner, n_send_cell_particles);
      // grid reconfiguration
      g.set_offset(out_block_ghosts.start);
      g.set_max_neighbor_distance(max_nbh_dist);
      g.set_dimension(out_dims);
      cells = g.cells();
      for (size_t k = 0; k < n_kept; k++) cells[s.m_kept[k].second] = std::move(s.m_kept_cells[k]);
      s.m_kept_cells.clear();
      es_cells.clear();
      es_cells.resize(g.number_of_cells());
      if (local_es_valid) {
        for (size_t k = 0; k < n_kept; k++) es_cells[s.m_kept[k].second] = std::move(s.m_kept_es[k]);
        s.m_kept_es.clear();
      }
      if (migrate_cell_values) {
        grid_cell_values->set_grid_dims(g.dimension());
        grid_cell_values->set_grid_offset(g.offset());
        grid_cell_values->set_ghost_layers(g.ghost_layers());
        grid_cell_values->data().assign(g.number_of_cells() * n_comp, static_cast<CellValueT>(0));
        const MergeOpT& merge = *merge_func;
        CellValueT* values = grid_cell_values->data().data();
        for (const auto& [old_c, new_c] : s.m_kept) {
          for (size_t k = 0; k < n_comp; k++) merge(values[new_c * n_comp + k], s.m_old_values[old_c * n_comp + k]);
        }
      }
    } else {
      // partitioning unchanged : only ghost cells are emptied
      const bool keep_storage = *keep_ghost_storage;
      for (size_t c = 0; c < n_cells_in; c++) {
        if (inside_grid_shell(in_dims, 0, in_gl, grid_index_to_ijk(in_dims, c))) {
          if (keep_storage) {
            empty_cell_keep_storage(cells[c], alloc);
          } else {
            release_cell_storage(cells[c], alloc);
          }
        }
      }
      if (es_active && !local_es_valid) {
        es_cells.clear();
        es_cells.resize(n_cells_in);
      }
    }
    // own particles that left the grid but stay in the local block
    for (uint64_t q = s.m_otb_begin[rank]; q < s.m_otb_begin[rank + 1]; q++) {
      s.m_recv[s.m_recv_begin[rank] + (q - s.m_otb_begin[rank])] = otb[s.m_otb_order[q]];
    }

    if (!s.m_requests.empty()) {
      MPI_Waitall(static_cast<int>(s.m_requests.size()), s.m_requests.data(), MPI_STATUSES_IGNORE);
    }
    MPI_Type_free(&particle_type);
    MPI_Type_free(&info_type);
    MPI_Type_free(&item_type);

    // ---------- 8. insertion of incoming particles ----------
    const size_t n_cells_out = g.number_of_cells();
    if (n_cells_out >= size_t(PARTICLE_STAYS)) {
      onika::fatal_error() << name() << ": too many cells (" << n_cells_out << ")" << std::endl;
    }
    s.m_in_cell.resize(n_in);
    s.m_error.assign(1, KernelErrorInfo{});
    if (n_in > 0) {
      LocateParams lp = make_locate_params(dom, g);
      lp.ghost_layers = lb_changed ? out_gl : in_gl;
      LocateIncomingFunctor<ParticleTuple> func = {s.m_recv.data(), lp, s.m_in_cell.data(), s.m_error.data()};
      onika::parallel::ParallelForOptions opts = {};
      opts.enable_gpu = use_gpu;
      onika::parallel::parallel_for(n_in, func, parallel_execution_context("migrate_locate"), opts);
    }
    if (s.m_error[0].count > 0) {
      const KernelErrorInfo e = s.m_error[0];
      const ParticleTuple t = s.m_recv[e.cell];
      onika::fatal_error() << name() << ": P" << rank << " received " << e.count
                           << " particle(s) outside of its grid, first one at " << t[field::rx] << "," << t[field::ry]
                           << "," << t[field::rz] << " (block=" << g.block() << ")" << std::endl;
    }
    // stable grouping of incoming particles by destination cell
    s.m_n_in.assign(n_cells_out, 0);
    for (uint64_t i = 0; i < n_in; i++) ++s.m_n_in[s.m_in_cell[i]];
    s.m_in_begin.resize(n_cells_out + 1);
    s.m_in_begin[n_cells_out] = exclusive_scan_host(s.m_n_in.data(), s.m_in_begin.data(), n_cells_out);
    s.m_keep.assign(n_cells_out, 0);
    s.m_in_cells.clear();
    s.m_resize_requests.clear();
    for (size_t c = 0; c < n_cells_out; c++) {
      if (s.m_n_in[c] > 0) {
        const uint32_t keep = cells[c].size();
        s.m_keep[c] = keep;
        s.m_in_cells.push_back(c);
        s.m_resize_requests.push_back(CellResizeRequest{static_cast<uint32_t>(c), keep, keep + s.m_n_in[c]});
      }
    }
    s.m_in_src.resize(n_in);
    s.m_in_dst_cell.resize(n_in);
    s.m_in_slot.resize(n_in);
    {
      std::vector<uint32_t>& cursor = s.m_n_in;  // reused as insertion cursor
      std::fill(cursor.begin(), cursor.end(), 0);
      for (uint64_t i = 0; i < n_in; i++) {
        const uint32_t c = s.m_in_cell[i];
        const uint32_t r = cursor[c]++;
        const uint64_t pos = s.m_in_begin[c] + r;
        s.m_in_src[pos] = i;
        s.m_in_dst_cell[pos] = c;
        s.m_in_slot[pos] = s.m_keep[c] + r;
      }
    }
    resize_cells_preserving_prefix(this, g, s.m_resize_requests, use_gpu, s.m_resize);
    if (n_in > 0) {
      ScatterTuplesFunctor<CellParticles*, ParticleTuple> func = {cells, s.m_recv.data(), s.m_in_src.data(),
                                                                  s.m_in_dst_cell.data(), s.m_in_slot.data()};
      onika::parallel::ParallelForOptions opts = {};
      opts.enable_gpu = use_gpu;
      onika::parallel::parallel_for(n_in, func, parallel_execution_context("migrate_scatter"), opts);
    }

    // ---------- 9. extra storage of incoming particles (host) ----------
    if (es_active && n_in > 0) {
      auto incoming_es_ref = [&](uint32_t i) -> ESParticleRef<ItemType> {
        const int src =
            static_cast<int>(std::upper_bound(s.m_recv_begin.begin(), s.m_recv_begin.end(), static_cast<uint64_t>(i)) -
                             s.m_recv_begin.begin() - 1);
        if (src == rank) {
          return otb_es_ref(s.m_otb_order[s.m_otb_begin[rank] + (i - s.m_recv_begin[rank])]);
        }
        const ESInfo& info = s.m_recv_infos[i];
        return {s.m_recv_items.data() + s.m_recv_item_begin[src] + info.offset, info.size, info.pid};
      };
      const size_t n_in_cells = s.m_in_cells.size();
#pragma omp parallel for schedule(dynamic, 16)
      for (size_t t = 0; t < n_in_cells; t++) {
        const uint32_t c = s.m_in_cells[t];
        CellES& es = es_cells[c];
        const uint32_t keep = s.m_keep[c];
        if (es.m_info.size() > keep) {  // inconsistent extra storage, should not happen
          es.m_info.resize(keep);
          const size_t end = keep > 0 ? es.m_info[keep - 1].offset + es.m_info[keep - 1].size : 0;
          es.m_data.resize(std::min(end, es.m_data.size()));
        } else if (es.m_info.size() < keep) {
          for (size_t p = es.m_info.size(); p < keep; p++) {
            uint64_t pid = 0;
            if constexpr (CellParticles::has_field(::exanb::field::id)) pid = cells[c][::exanb::field::id][p];
            es.m_info.push_back(ESInfo{es.m_data.size(), 0, pid});
          }
        }
        const uint64_t qb = s.m_in_begin[c];
        const uint64_t qe = s.m_in_begin[c + 1];
        uint64_t n_items = 0;
        for (uint64_t q = qb; q < qe; q++) n_items += incoming_es_ref(s.m_in_src[q]).size;
        uint64_t offset = es.m_data.size();
        es.m_info.resize(keep + (qe - qb));
        es.m_data.resize(offset + n_items);
        for (uint64_t q = qb; q < qe; q++) {
          const auto ref = incoming_es_ref(s.m_in_src[q]);
          es.m_info[keep + (q - qb)] = ESInfo{offset, ref.size, ref.pid};
          if (ref.size > 0) std::copy(ref.items, ref.items + ref.size, es.m_data.data() + offset);
          offset += ref.size;
        }
      }
    }

    // ---------- 10. per cell values received from other processors ----------
    if (migrate_cell_values && !s.m_recv_values.empty()) {
      const MergeOpT& merge = *merge_func;
      CellValueT* values = grid_cell_values->data().data();
      const size_t stride = n_comp + 3;
      if (s.m_recv_values.size() % stride != 0) {
        onika::fatal_error() << name() << ": bad cell values message" << std::endl;
      }
      for (size_t v = 0; v < s.m_recv_values.size(); v += stride) {
        const IJK abs_loc = {static_cast<ssize_t>(s.m_recv_values[v]), static_cast<ssize_t>(s.m_recv_values[v + 1]),
                             static_cast<ssize_t>(s.m_recv_values[v + 2])};
        const IJK loc = abs_loc - g.offset();
        if (!grid_has_cell(g.dimension(), loc)) {
          onika::fatal_error() << name() << ": received cell values for cell " << abs_loc << " outside of grid "
                               << g.block() << std::endl;
        }
        const size_t c = grid_ijk_to_index(g.dimension(), loc);
        for (size_t k = 0; k < n_comp; k++) merge(values[c * n_comp + k], s.m_recv_values[v + 3 + k]);
      }
    }

    otb.clear();
    otb_es.clear();
    g.rebuild_particle_offsets();

    ldbg << name() << ": gpu=" << std::boolalpha << use_gpu << ", lb_changed=" << lb_changed << ", es=" << es_active
         << ", sent=" << n_send << " (" << n_send_cells << " cells), received=" << n_in << " (own=" << n_self
         << "), otb lost=" << n_otb_lost << ", particles lost=" << n_lost_particles
         << ", reallocated cells with copy=" << s.m_resize.m_view_cell.size() << std::endl;
  }
};

}  // namespace particle_motion
}  // namespace exaDEM

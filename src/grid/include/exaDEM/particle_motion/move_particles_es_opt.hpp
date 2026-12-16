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

#include <exaDEM/particle_motion/particle_motion_common.hpp>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

namespace exaDEM {
namespace particle_motion {

/*
 * Kernel 1 : one block per inner cell. Computes the move code of each particle (stays, destination cell, or outside
 * the local grid) and counts outgoing particles per cell.
 */
template <class CellsT>
struct ClassifyMovesFunctor {
  CellsT m_cells = nullptr;
  LocateParams m_params = {};
  IJK m_inner_dims = {0, 0, 0};
  uint32_t m_n_cells = 0;
  const uint64_t* m_cell_offset = nullptr;
  uint32_t* m_move_code = nullptr;
  uint32_t* m_n_out = nullptr;
  KernelErrorInfo* m_error = nullptr;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t b) const {
    const IJK inner = grid_index_to_ijk(m_inner_dims, b);
    const ssize_t gl = m_params.ghost_layers;
    const IJK src_loc = {inner.i + gl, inner.j + gl, inner.k + gl};
    const size_t cell_i = grid_ijk_to_index(m_params.grid_dims, src_loc);
    const double* __restrict__ rx = m_cells[cell_i][::exanb::field::rx];
    const double* __restrict__ ry = m_cells[cell_i][::exanb::field::ry];
    const double* __restrict__ rz = m_cells[cell_i][::exanb::field::rz];
    const uint32_t n = m_cells[cell_i].size();
    uint32_t* __restrict__ codes = m_move_code + m_cell_offset[cell_i];
    for (uint32_t j = ONIKA_CU_THREAD_IDX; j < n; j += ONIKA_CU_BLOCK_SIZE) {
      Vec3d r = {rx[j], ry[j], rz[j]};
      const int mirror = check_mirror_crossing(m_params, r);
      if (mirror != 0) {
        const int axis = (mirror > 0 ? mirror : -mirror) - 1;
        report_kernel_error(m_error, cell_i, j, mirror, axis == 0 ? r.x : (axis == 1 ? r.y : r.z));
      }
      const uint32_t code = classify_particle(m_params, src_loc, r, m_n_cells);
      codes[j] = code;
      if (code != PARTICLE_STAYS) {
        ONIKA_CU_ATOMIC_ADD(m_n_out[cell_i], 1u);
      }
    }
  }
};

/*
 * Kernel 2 : one block per cell having outgoing particles. Lists outgoing particles in increasing index order (this
 * gives a deterministic global ordering of moves), then copies them, with periodic correction applied, into a
 * contiguous buffer.
 */
template <class CellsT, class TupleT>
struct GatherMovesFunctor {
  CellsT m_cells = nullptr;
  LocateParams m_params = {};
  const uint32_t* m_src_cells = nullptr;
  const uint64_t* m_move_base = nullptr;
  const uint64_t* m_cell_offset = nullptr;
  const uint32_t* m_move_code = nullptr;
  uint32_t* m_move_src_cell = nullptr;
  uint32_t* m_move_src_idx = nullptr;
  uint32_t* m_move_dst = nullptr;
  TupleT* m_gather = nullptr;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t b) const {
    const uint32_t c = m_src_cells[b];
    const uint64_t begin = m_move_base[b];
    const uint64_t end = m_move_base[b + 1];
    if (ONIKA_CU_THREAD_IDX == 0) {
      const uint32_t* __restrict__ codes = m_move_code + m_cell_offset[c];
      const uint32_t n = m_cells[c].size();
      uint64_t k = begin;
      for (uint32_t j = 0; j < n; j++) {
        const uint32_t code = codes[j];
        if (code != PARTICLE_STAYS) {
          m_move_src_cell[k] = c;
          m_move_src_idx[k] = j;
          m_move_dst[k] = code;
          ++k;
        }
      }
    }
    ONIKA_CU_BLOCK_SYNC();
    for (uint64_t k = begin + ONIKA_CU_THREAD_IDX; k < end; k += ONIKA_CU_BLOCK_SIZE) {
      TupleT t = m_cells[c][m_move_src_idx[k]];
      Vec3d r = {t[::exanb::field::rx], t[::exanb::field::ry], t[::exanb::field::rz]};
      periodic_location(m_params, r);
      t[::exanb::field::rx] = r.x;
      t[::exanb::field::ry] = r.y;
      t[::exanb::field::rz] = r.z;
      m_gather[k] = t;
    }
  }
};

/*
 * Kernel 3 : one block per cell having holes to fill. hole[k] <- tail[k], holes and tails are disjoint sets.
 */
template <class CellsT>
struct CompactCellsFunctor {
  CellsT m_cells = nullptr;
  const uint32_t* m_cell_idx = nullptr;
  const uint64_t* m_pair_begin = nullptr;
  const uint32_t* m_hole = nullptr;
  const uint32_t* m_tail = nullptr;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t b) const {
    const uint32_t c = m_cell_idx[b];
    const uint64_t end = m_pair_begin[b + 1];
    for (uint64_t k = m_pair_begin[b] + ONIKA_CU_THREAD_IDX; k < end; k += ONIKA_CU_BLOCK_SIZE) {
      m_cells[c].set_tuple(m_hole[k], m_cells[c][m_tail[k]]);
    }
  }
};

}  // namespace particle_motion
}  // namespace exaDEM

namespace onika {
namespace parallel {
template <class CellsT>
struct BlockParallelForFunctorTraits<exaDEM::particle_motion::ClassifyMovesFunctor<CellsT>> {
  static inline constexpr bool CudaCompatible = true;
};
template <class CellsT, class TupleT>
struct BlockParallelForFunctorTraits<exaDEM::particle_motion::GatherMovesFunctor<CellsT, TupleT>> {
  static inline constexpr bool CudaCompatible = true;
};
template <class CellsT>
struct BlockParallelForFunctorTraits<exaDEM::particle_motion::CompactCellsFunctor<CellsT>> {
  static inline constexpr bool CudaCompatible = true;
};
}  // namespace parallel
}  // namespace onika

namespace exaDEM {
namespace particle_motion {

template <class GridT, class ItemType>
struct MoveParticlesOptScratch {
  using CellParticles = typename GridT::CellParticles;
  using ParticleTuple = typename CellParticles::TupleValueType;
  // arrays accessed by kernels
  MMVector<uint64_t> m_cell_offset;
  MMVector<uint32_t> m_move_code;
  MMVector<uint32_t> m_n_out;
  MMVector<KernelErrorInfo> m_error;
  MMVector<uint32_t> m_src_cells;
  MMVector<uint64_t> m_move_base;
  MMVector<uint32_t> m_move_src_cell;
  MMVector<uint32_t> m_move_src_idx;
  MMVector<uint32_t> m_move_dst;
  MMVector<ParticleTuple> m_gather;
  MMVector<uint32_t> m_comp_cells;
  MMVector<uint64_t> m_comp_begin;
  MMVector<uint32_t> m_comp_hole;
  MMVector<uint32_t> m_comp_tail;
  MMVector<uint32_t> m_in_src;  // incoming particles, grouped by destination cell : index in m_gather
  MMVector<uint32_t> m_in_cell;
  MMVector<uint32_t> m_in_slot;
  CellResizeScratch<GridT> m_resize;
  // host only arrays
  std::vector<uint32_t> m_n_in;
  std::vector<uint32_t> m_slot_cursor;
  std::vector<uint64_t> m_in_begin;  // per cell, CSR over m_in_src
  std::vector<uint64_t> m_pair_begin_of_cell;
  std::vector<uint64_t> m_pair_end_of_cell;
  std::vector<uint32_t> m_otb_moves;
  std::vector<uint32_t> m_touched;
  std::vector<CellResizeRequest> m_resize_requests;
  std::vector<uint64_t> m_es_info_base;
  std::vector<uint64_t> m_es_item_base;
  std::vector<ESInfo> m_es_infos;
  std::vector<ItemType> m_es_items;
};

/*
 * Optimized replacement of exanb::MovePaticlesWithES (move_particles_interaction), CPU (OpenMP) or GPU execution.
 * Slots are identical to the original operator so that it can be swapped in YAML.
 */
template <class GridT, class ItemType, bool UseGPU>
class MoveParticlesESOpt : public onika::scg::OperatorNode {
  using CellParticles = typename GridT::CellParticles;
  using ParticleTuple = typename CellParticles::TupleValueType;
  using ParticleVector = std::vector<ParticleTuple>;
  using GridES = GridExtraDynamicDataStorageT<ItemType>;
  using CellES = CellExtraDynamicDataStorageT<ItemType>;
  using OTBES = ExtraDynamicDataStorageCellMoveBufferT<ItemType>;
  using Scratch = MoveParticlesOptScratch<GridT, ItemType>;

  ADD_SLOT(Domain, domain, INPUT, REQUIRED);
  ADD_SLOT(GridT, grid, INPUT_OUTPUT);
  ADD_SLOT(ParticleVector, otb_particles, OUTPUT, DocString{"Particles leaving the local grid"});
  ADD_SLOT(GridES, ges, INPUT_OUTPUT, REQUIRED, DocString{"Per particle extra storage (interaction history)"});
  ADD_SLOT(OTBES, bes, INPUT_OUTPUT, OTBES{}, DocString{"Extra storage of particles leaving the local grid"});
  ADD_SLOT(Scratch, move_particles_opt_scratch, PRIVATE);

 public:
  inline std::string documentation() const override final {
    return R"EOF(
Moves particles across cells after their positions changed, and moves their extra storage (interaction history)
accordingly. Particles leaving the local grid (or entering a ghost cell) are stored in otb_particles (and their extra
storage in bes) to be sent to their new owner by migrate_cell_particles_interaction[_opt|_gpu].
Same slots as move_particles_interaction, optimized implementation :
- deterministic result (independent of thread count), same algorithm on CPU and GPU,
- no global critical section, at most one reallocation per cell,
- extra storage rebuilt only for modified cells,
- _gpu variant : particle data is only processed by GPU kernels.
)EOF";
  }

  inline void execute() override final {
    const bool use_gpu = UseGPU && gpu_execution_available();
    GridT& g = *grid;
    ParticleVector& otb = *otb_particles;
    OTBES& otb_es = *bes;
    Scratch& s = *move_particles_opt_scratch;

    otb.clear();
    otb_es.clear();

    const size_t n_cells = g.number_of_cells();
    if (n_cells == 0) {
      return;
    }
    if (n_cells >= size_t(PARTICLE_STAYS)) {
      onika::fatal_error() << name() << ": too many cells (" << n_cells << ")" << std::endl;
    }
    CellParticles* const cells = g.cells();
    const IJK dims = g.dimension();
    const ssize_t gl = g.ghost_layers();
    const IJK inner_dims = {std::max(dims.i - 2 * gl, ssize_t(0)), std::max(dims.j - 2 * gl, ssize_t(0)),
                            std::max(dims.k - 2 * gl, ssize_t(0))};
    const size_t n_inner_cells = inner_dims.i * inner_dims.j * inner_dims.k;
    const LocateParams lp = make_locate_params(*domain, g);

    auto& es_cells = ges->m_data;
    const bool has_es = (es_cells.size() == n_cells);
    if (!has_es && !es_cells.empty()) {
      onika::lerr << name() << ": extra storage has " << es_cells.size() << " cells, grid has " << n_cells
                  << " cells. Extra storage is ignored." << std::endl;
    }

    // ---------- 1. per cell particle offsets ----------
    s.m_cell_offset.resize(n_cells + 1);
    uint64_t n_particles = 0;
    for (size_t c = 0; c < n_cells; c++) {
      s.m_cell_offset[c] = n_particles;
      n_particles += cells[c].size();
    }
    s.m_cell_offset[n_cells] = n_particles;
    if (s.m_move_code.size() < n_particles) {
      s.m_move_code.resize(n_particles);
    }
    s.m_n_out.assign(n_cells, 0);
    s.m_error.assign(1, KernelErrorInfo{});

    // ---------- 2. classification kernel ----------
    if (n_inner_cells > 0 && n_particles > 0) {
      ClassifyMovesFunctor<CellParticles*> func = {cells,
                                                   lp,
                                                   inner_dims,
                                                   static_cast<uint32_t>(n_cells),
                                                   s.m_cell_offset.data(),
                                                   s.m_move_code.data(),
                                                   s.m_n_out.data(),
                                                   s.m_error.data()};
      onika::parallel::BlockParallelForOptions opts = {};
      opts.enable_gpu = use_gpu;
      onika::parallel::block_parallel_for(n_inner_cells, func, parallel_execution_context("move_classify"), opts);
    }
    if (s.m_error[0].count > 0) {
      const KernelErrorInfo e = s.m_error[0];
      const int axis = (e.code > 0 ? e.code : -e.code) - 1;
      onika::fatal_error() << "Cell#" << e.cell << "/P#" << e.particle << " crossed " << char('X' + axis)
                           << (e.code > 0 ? "- mirror" : "+ mirror") << " : " << char('X' + axis) << "=" << e.value
                           << " (" << e.count << " particle(s) crossed a mirror boundary)" << std::endl;
    }

    // ---------- 3. outgoing particles count and offsets ----------
    s.m_src_cells.clear();
    s.m_move_base.clear();
    uint64_t n_moves = 0;
    for (size_t c = 0; c < n_cells; c++) {
      if (s.m_n_out[c] > 0) {
        s.m_src_cells.push_back(c);
        s.m_move_base.push_back(n_moves);
        n_moves += s.m_n_out[c];
      }
    }
    s.m_move_base.push_back(n_moves);
    if (n_moves == 0) {
      ldbg << name() << ": no particle moved" << std::endl;
      g.rebuild_particle_offsets();
      return;
    }
    if (n_moves >= std::numeric_limits<uint32_t>::max()) {
      onika::fatal_error() << name() << ": too many moving particles (" << n_moves << ")" << std::endl;
    }

    // ---------- 4. gather moving particles ----------
    s.m_move_src_cell.resize(n_moves);
    s.m_move_src_idx.resize(n_moves);
    s.m_move_dst.resize(n_moves);
    if (s.m_gather.size() < n_moves) {
      s.m_gather.resize(n_moves);  // grow only : avoids host side initialization of managed memory at each call
    }
    {
      GatherMovesFunctor<CellParticles*, ParticleTuple> func = {cells,
                                                                lp,
                                                                s.m_src_cells.data(),
                                                                s.m_move_base.data(),
                                                                s.m_cell_offset.data(),
                                                                s.m_move_code.data(),
                                                                s.m_move_src_cell.data(),
                                                                s.m_move_src_idx.data(),
                                                                s.m_move_dst.data(),
                                                                s.m_gather.data()};
      onika::parallel::BlockParallelForOptions opts = {};
      opts.enable_gpu = use_gpu;
      onika::parallel::block_parallel_for(s.m_src_cells.size(), func, parallel_execution_context("move_gather"), opts);
    }

    // ---------- 5. host side plan ----------
    // 5.a incoming particles per cell, particles leaving the grid
    s.m_n_in.assign(n_cells, 0);
    s.m_otb_moves.clear();
    for (uint64_t k = 0; k < n_moves; k++) {
      const uint32_t d = s.m_move_dst[k];
      if (d >= n_cells) {
        s.m_otb_moves.push_back(k);
      } else {
        ++s.m_n_in[d];
      }
    }
    // 5.b destination slots : incoming particles are appended after kept particles, in move order (deterministic)
    s.m_in_begin.resize(n_cells + 1);
    const uint64_t n_incoming = exclusive_scan_host(s.m_n_in.data(), s.m_in_begin.data(), n_cells);
    s.m_in_begin[n_cells] = n_incoming;
    s.m_slot_cursor.assign(n_cells, 0);
    s.m_in_src.resize(n_incoming);
    s.m_in_cell.resize(n_incoming);
    s.m_in_slot.resize(n_incoming);
    for (uint64_t k = 0; k < n_moves; k++) {
      const uint32_t d = s.m_move_dst[k];
      if (d < n_cells) {
        const uint32_t rank_in_cell = s.m_slot_cursor[d]++;
        const uint64_t pos = s.m_in_begin[d] + rank_in_cell;
        const uint32_t keep = (s.m_cell_offset[d + 1] - s.m_cell_offset[d]) - s.m_n_out[d];
        s.m_in_src[pos] = k;
        s.m_in_cell[pos] = d;
        s.m_in_slot[pos] = keep + rank_in_cell;
      }
    }
    // 5.c compaction : holes (removed particles below the new size) are filled with surviving particles located at or
    // beyond the new size, both taken in increasing order
    s.m_pair_begin_of_cell.assign(n_cells, 0);
    s.m_pair_end_of_cell.assign(n_cells, 0);
    s.m_comp_cells.clear();
    s.m_comp_begin.clear();
    s.m_comp_hole.clear();
    s.m_comp_tail.clear();
    for (size_t b = 0; b < s.m_src_cells.size(); b++) {
      const uint32_t c = s.m_src_cells[b];
      const uint32_t n = s.m_cell_offset[c + 1] - s.m_cell_offset[c];
      const uint64_t mb = s.m_move_base[b];
      const uint64_t me = s.m_move_base[b + 1];
      const uint32_t keep = n - static_cast<uint32_t>(me - mb);
      const uint64_t pair_begin = s.m_comp_hole.size();
      uint64_t hi = mb;
      while (hi < me && s.m_move_src_idx[hi] < keep) {
        s.m_comp_hole.push_back(s.m_move_src_idx[hi]);
        ++hi;
      }
      if (hi > mb) {
        for (uint32_t j = keep; j < n; j++) {
          if (hi < me && s.m_move_src_idx[hi] == j) {
            ++hi;
          } else {
            s.m_comp_tail.push_back(j);
          }
        }
        assert(s.m_comp_tail.size() == s.m_comp_hole.size());
        s.m_comp_cells.push_back(c);
        s.m_comp_begin.push_back(pair_begin);
      }
      s.m_pair_begin_of_cell[c] = pair_begin;
      s.m_pair_end_of_cell[c] = s.m_comp_hole.size();
    }
    s.m_comp_begin.push_back(s.m_comp_hole.size());
    // 5.d touched cells and their new sizes
    s.m_touched.clear();
    s.m_resize_requests.clear();
    for (size_t c = 0; c < n_cells; c++) {
      if (s.m_n_out[c] > 0 || s.m_n_in[c] > 0) {
        const uint32_t n = s.m_cell_offset[c + 1] - s.m_cell_offset[c];
        const uint32_t keep = n - s.m_n_out[c];
        s.m_touched.push_back(c);
        s.m_resize_requests.push_back(CellResizeRequest{static_cast<uint32_t>(c), keep, keep + s.m_n_in[c]});
      }
    }

    // ---------- 6. extra storage (host), done while particle data is still unmodified ----------
    if (has_es) {
      move_extra_storage(cells, es_cells, otb_es, s);
    }

    // ---------- 7. compaction kernel ----------
    if (!s.m_comp_cells.empty()) {
      CompactCellsFunctor<CellParticles*> func = {cells, s.m_comp_cells.data(), s.m_comp_begin.data(),
                                                  s.m_comp_hole.data(), s.m_comp_tail.data()};
      onika::parallel::BlockParallelForOptions opts = {};
      opts.enable_gpu = use_gpu;
      onika::parallel::block_parallel_for(s.m_comp_cells.size(), func, parallel_execution_context("move_compact"),
                                          opts);
    }

    // ---------- 8. cell storage resize (at most one reallocation per cell) ----------
    resize_cells_preserving_prefix(this, g, s.m_resize_requests, use_gpu, s.m_resize);

    // ---------- 9. scatter incoming particles ----------
    if (n_incoming > 0) {
      ScatterTuplesFunctor<CellParticles*, ParticleTuple> func = {cells, s.m_gather.data(), s.m_in_src.data(),
                                                                  s.m_in_cell.data(), s.m_in_slot.data()};
      onika::parallel::ParallelForOptions opts = {};
      opts.enable_gpu = use_gpu;
      onika::parallel::parallel_for(n_incoming, func, parallel_execution_context("move_scatter"), opts);
    }

    // ---------- 10. particles leaving the grid ----------
    otb.resize(s.m_otb_moves.size());
    for (size_t i = 0; i < s.m_otb_moves.size(); i++) {
      otb[i] = s.m_gather[s.m_otb_moves[i]];
    }

    g.rebuild_particle_offsets();

    ldbg << name() << ": gpu=" << std::boolalpha << use_gpu << ", particles=" << n_particles << ", moves=" << n_moves
         << ", otb=" << otb.size() << ", touched cells=" << s.m_touched.size()
         << ", reallocated cells with copy=" << s.m_resize.m_view_cell.size() << std::endl;
  }

 private:
  // extra storage reference of particle p of cell c. if extra storage is not consistent with particle data, returns
  // an empty storage (particle id taken from particle data)
  template <class ESCellsT>
  static inline ESParticleRef<ItemType> es_ref_of(const ESCellsT& es_cells, CellParticles* cells, size_t c, size_t p) {
    const CellES& es = es_cells[c];
    if (p < es.m_info.size()) {
      return es_particle(es, p);
    }
    uint64_t pid = 0;
    if constexpr (CellParticles::has_field(::exanb::field::id)) {
      pid = cells[c][::exanb::field::id][p];
    }
    return {nullptr, 0, pid};
  }

  // rebuilds extra storage of modified cells, and builds extra storage of particles leaving the grid.
  // must be called before any particle data modification.
  template <class ESCellsT>
  inline void move_extra_storage(CellParticles* cells, ESCellsT& es_cells, OTBES& otb_es, Scratch& s) {
    const size_t n_touched = s.m_touched.size();

    // new content of cell c : position j < keep comes from (c, j), or from (c, tail) if j is a hole,
    // position j >= keep comes from incoming move (src_cell, src_idx)
    auto for_each_new_particle = [&s](size_t t, auto&& func) {
      const uint32_t c = s.m_touched[t];
      const uint32_t n = s.m_cell_offset[c + 1] - s.m_cell_offset[c];
      const uint32_t keep = n - s.m_n_out[c];
      uint64_t pk = s.m_pair_begin_of_cell[c];
      const uint64_t pe = s.m_pair_end_of_cell[c];
      for (uint32_t j = 0; j < keep; j++) {
        if (pk < pe && s.m_comp_hole[pk] == j) {
          func(j, c, s.m_comp_tail[pk]);
          ++pk;
        } else {
          func(j, c, j);
        }
      }
      const uint64_t ib = s.m_in_begin[c];
      const uint64_t ie = s.m_in_begin[c + 1];
      for (uint64_t q = ib; q < ie; q++) {
        const uint32_t k = s.m_in_src[q];
        func(keep + static_cast<uint32_t>(q - ib), s.m_move_src_cell[k], s.m_move_src_idx[k]);
      }
    };

    // number of particles and items of each modified cell
    s.m_es_info_base.assign(n_touched + 1, 0);
    s.m_es_item_base.assign(n_touched + 1, 0);
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t t = 0; t < n_touched; t++) {
      uint64_t n_items = 0;
      for_each_new_particle(
          t, [&](uint32_t, uint32_t sc, uint32_t sp) { n_items += es_ref_of(es_cells, cells, sc, sp).size; });
      const uint32_t c = s.m_touched[t];
      s.m_es_info_base[t] = (s.m_cell_offset[c + 1] - s.m_cell_offset[c]) - s.m_n_out[c] + s.m_n_in[c];
      s.m_es_item_base[t] = n_items;
    }
    const uint64_t total_infos = exclusive_scan_host(s.m_es_info_base.data(), s.m_es_info_base.data(), n_touched);
    const uint64_t total_items = exclusive_scan_host(s.m_es_item_base.data(), s.m_es_item_base.data(), n_touched);
    s.m_es_info_base[n_touched] = total_infos;
    s.m_es_item_base[n_touched] = total_items;

    // new content is built in host buffers, while every source cell is still unmodified
    s.m_es_infos.resize(total_infos);
    s.m_es_items.resize(total_items);
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t t = 0; t < n_touched; t++) {
      ESInfo* infos = s.m_es_infos.data() + s.m_es_info_base[t];
      ItemType* items = s.m_es_items.data() + s.m_es_item_base[t];
      ESUInt offset = 0;
      for_each_new_particle(t, [&](uint32_t j, uint32_t sc, uint32_t sp) {
        const auto ref = es_ref_of(es_cells, cells, sc, sp);
        infos[j] = ESInfo{offset, ref.size, ref.pid};
        if (ref.size > 0) {
          std::copy(ref.items, ref.items + ref.size, items + offset);
        }
        offset += ref.size;
      });
    }

    // extra storage of particles leaving the grid, in the same order as otb_particles
    build_otb_extra_storage(otb_es, s.m_otb_moves.size(), [&](size_t i) -> ESParticleRef<ItemType> {
      const uint32_t k = s.m_otb_moves[i];
      const uint32_t sc = s.m_move_src_cell[k];
      const uint32_t sp = s.m_move_src_idx[k];
      const CellES& es = es_cells[sc];
      if (sp < es.m_info.size()) {
        return es_particle(es, sp);
      }
      uint64_t pid = 0;
      if constexpr (CellParticles::has_field(::exanb::field::id)) {
        pid = s.m_gather[k][::exanb::field::id];
      }
      return {nullptr, 0, pid};
    });

    // copy back into cells (reuses existing capacity)
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t t = 0; t < n_touched; t++) {
      CellES& es = es_cells[s.m_touched[t]];
      assign_range(es.m_info, s.m_es_infos.data() + s.m_es_info_base[t], s.m_es_info_base[t + 1] - s.m_es_info_base[t]);
      assign_range(es.m_data, s.m_es_items.data() + s.m_es_item_base[t], s.m_es_item_base[t + 1] - s.m_es_item_base[t]);
    }
  }
};

}  // namespace particle_motion
}  // namespace exaDEM

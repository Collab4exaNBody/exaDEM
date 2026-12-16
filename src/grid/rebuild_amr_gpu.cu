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
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>
#include <onika/cuda/cuda.h>
#include <onika/memory/allocator.h>
#include <onika/parallel/block_parallel_for.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>
#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/amr/amr_grid.h>
#include <exanb/amr/amr_grid_algorithm.h>

namespace exaDEM {
using namespace exanb;

namespace amr_gpu {

template <class T>
using MMVector = onika::memory::CudaMMVector<T>;

// a cell whose particles are sorted by sub cell
struct AmrWorkCell {
  uint64_t particle_offset = 0;  // first index of the cell's particles in key and destination arrays
  uint64_t count_offset = 0;     // first index of the cell's sub cell counters
  uint64_t sg_start = 0;         // first index of the cell's sub grid offsets in AmrGrid::m_sub_grid_cells
  uint32_t cell = 0;
  uint32_t side = 0;  // sub grid resolution : side x side x side sub cells
};

// a cell whose particle order changes
struct AmrPermutedCell {
  uint64_t particle_offset = 0;  // first index of the cell's particles in the destination array
  uint64_t tmp_offset = 0;       // first index of the cell's particles in the temporary tuple buffer
  uint32_t cell = 0;
};

ONIKA_HOST_DEVICE_FUNC inline ssize_t clamp_index(ssize_t x, ssize_t hi) { return x < 0 ? 0 : (x > hi ? hi : x); }

// sub cell index of a particle given its parametric coordinates in its cell : same computation as
// exanb::project_particles_in_sub_grids (scan order of sub cells, SUBRES^3 sub-sub cells when subres > 1)
ONIKA_HOST_DEVICE_FUNC inline uint32_t sub_cell_index(const Vec3d& pc, ssize_t side, ssize_t subres) {
  const ssize_t sgi = clamp_index(static_cast<ssize_t>(pc.x * side), side - 1);
  const ssize_t sgj = clamp_index(static_cast<ssize_t>(pc.y * side), side - 1);
  const ssize_t sgk = clamp_index(static_cast<ssize_t>(pc.z * side), side - 1);
  ssize_t sgindex = grid_ijk_to_index(IJK{side, side, side}, IJK{sgi, sgj, sgk});
  if (subres > 1) {
    const ssize_t ssgi = clamp_index(static_cast<ssize_t>(pc.x * side * subres), (side * subres) - 1) % subres;
    const ssize_t ssgj = clamp_index(static_cast<ssize_t>(pc.y * side * subres), (side * subres) - 1) % subres;
    const ssize_t ssgk = clamp_index(static_cast<ssize_t>(pc.z * side * subres), (side * subres) - 1) % subres;
    ssize_t zc = 0;
    if (subres == 4) {  // 3D 2-bits Z-Order
      zc = ((ssgk & 2) << 4) | ((ssgj & 2) << 3) | ((ssgi & 2) << 2) | ((ssgk & 1) << 2) | ((ssgj & 1) << 1) |
           (ssgi & 1);
    } else {
      zc = ssgk * subres * subres + ssgj * subres + ssgi;
    }
    sgindex = sgindex * (subres * subres * subres) + zc;
  }
  return static_cast<uint32_t>(sgindex);
}

/*
 * Kernel 1 : one block per cell to sort. Computes the sub cell of each particle, then (thread 0) the destination of
 * each particle in a stable counting sort (same order as exanb::project_particles_in_sub_grids) and the cell's sub
 * grid offsets.
 */
template <class CellsT>
struct AmrSortFunctor {
  CellsT m_cells = nullptr;
  const AmrWorkCell* m_work = nullptr;
  uint32_t* m_keys = nullptr;
  uint32_t* m_dest = nullptr;
  uint32_t* m_counts = nullptr;
  uint32_t* m_sub_grid_cells = nullptr;
  uint32_t* m_permuted = nullptr;
  IJK m_dims = {0, 0, 0};
  IJK m_offset = {0, 0, 0};
  Vec3d m_origin = {0.0, 0.0, 0.0};
  double m_cell_size = 0.0;
  ssize_t m_subres = 1;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t w) const {
    const AmrWorkCell wc = m_work[w];
    const size_t c = wc.cell;
    const uint32_t n = m_cells[c].size();
    const ssize_t side = wc.side;
    const uint32_t subres3 = static_cast<uint32_t>(m_subres * m_subres * m_subres);
    const uint32_t n_sub = static_cast<uint32_t>(side * side * side) * subres3;
    uint32_t* __restrict__ counts = m_counts + wc.count_offset;
    uint32_t* __restrict__ keys = m_keys + wc.particle_offset;
    uint32_t* __restrict__ dest = m_dest + wc.particle_offset;

    for (uint32_t k = ONIKA_CU_THREAD_IDX; k < n_sub; k += ONIKA_CU_BLOCK_SIZE) counts[k] = 0;
    ONIKA_CU_BLOCK_SYNC();

    const IJK loc = grid_index_to_ijk(m_dims, c);
    const Vec3d cell_low = m_origin + ((m_offset + loc) * m_cell_size);  // as in Grid::particle_pcoord
    const double* __restrict__ rx = m_cells[c][::exanb::field::rx];
    const double* __restrict__ ry = m_cells[c][::exanb::field::ry];
    const double* __restrict__ rz = m_cells[c][::exanb::field::rz];
    for (uint32_t p = ONIKA_CU_THREAD_IDX; p < n; p += ONIKA_CU_BLOCK_SIZE) {
      const Vec3d pc = (Vec3d{rx[p], ry[p], rz[p]} - cell_low) / m_cell_size;
      const uint32_t key = sub_cell_index(pc, side, m_subres);
      keys[p] = key;
      ONIKA_CU_ATOMIC_ADD(counts[key], 1u);
    }
    ONIKA_CU_BLOCK_SYNC();

    if (ONIKA_CU_THREAD_IDX == 0) {
      // counts[k] becomes the first index of sub cell k
      uint32_t sum = 0;
      for (uint32_t k = 0; k < n_sub; k++) {
        const uint32_t count = counts[k];
        counts[k] = sum;
        sum += count;
      }
      // stable destinations : particles keep their relative order inside a sub cell
      uint32_t permuted = 0;
      for (uint32_t p = 0; p < n; p++) {
        const uint32_t d = counts[keys[p]]++;
        dest[p] = d;
        permuted |= (d != p) ? 1u : 0u;
      }
      // counts[k] is now the end of sub cell k. sub grid offsets are the ends of the low resolution sub cells, except
      // the last one
      const uint32_t sgsize = static_cast<uint32_t>(side * side * side) - 1;
      for (uint32_t k = 0; k < sgsize; k++) m_sub_grid_cells[wc.sg_start + k] = counts[(k + 1) * subres3 - 1];
      m_permuted[w] = permuted;
    }
  }
};

/*
 * Kernel 2 : one block per cell whose particle order changes. Particles are copied to their destination in a
 * temporary buffer, then back to the cell.
 */
template <class CellsT, class TupleT>
struct AmrPermuteFunctor {
  CellsT m_cells = nullptr;
  const AmrPermutedCell* m_perm = nullptr;
  const uint32_t* m_dest = nullptr;
  TupleT* m_tmp = nullptr;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t b) const {
    const AmrPermutedCell pc = m_perm[b];
    const size_t c = pc.cell;
    const uint32_t n = m_cells[c].size();
    const uint32_t* __restrict__ dest = m_dest + pc.particle_offset;
    TupleT* __restrict__ tmp = m_tmp + pc.tmp_offset;
    for (uint32_t p = ONIKA_CU_THREAD_IDX; p < n; p += ONIKA_CU_BLOCK_SIZE) tmp[dest[p]] = m_cells[c][p];
    ONIKA_CU_BLOCK_SYNC();
    for (uint32_t p = ONIKA_CU_THREAD_IDX; p < n; p += ONIKA_CU_BLOCK_SIZE) m_cells[c].set_tuple(p, tmp[p]);
  }
};

template <class TupleT>
struct RebuildAmrScratch {
  MMVector<AmrWorkCell> m_work;
  MMVector<AmrPermutedCell> m_perm;
  MMVector<uint32_t> m_keys;
  MMVector<uint32_t> m_dest;
  MMVector<uint32_t> m_counts;
  MMVector<uint32_t> m_permuted;
  MMVector<TupleT> m_tmp;
  std::vector<uint32_t> m_side;
  std::vector<size_t> m_batch_begin;
};

// grow only : avoids reallocations and host side initialization of device data
template <class VecT>
inline void grow(VecT& v, size_t n) {
  if (v.size() < n) v.resize(n);
}

}  // namespace amr_gpu
}  // namespace exaDEM

namespace onika {
namespace parallel {
template <class CellsT>
struct BlockParallelForFunctorTraits<exaDEM::amr_gpu::AmrSortFunctor<CellsT>> {
  static inline constexpr bool CudaCompatible = true;
};
template <class CellsT, class TupleT>
struct BlockParallelForFunctorTraits<exaDEM::amr_gpu::AmrPermuteFunctor<CellsT, TupleT>> {
  static inline constexpr bool CudaCompatible = true;
};
}  // namespace parallel
}  // namespace onika

namespace exaDEM {

template <class GridT>
class RebuildAmrGPU : public OperatorNode {
  using CellParticles = typename GridT::CellParticles;
  using ParticleTuple = typename CellParticles::TupleValueType;
  using Scratch = amr_gpu::RebuildAmrScratch<ParticleTuple>;

  ADD_SLOT(double, sub_grid_density, INPUT, 5.0);
  ADD_SLOT(long, enforced_ordering, INPUT, 1);
  ADD_SLOT(GridT, grid, INPUT_OUTPUT);
  ADD_SLOT(AmrGrid, amr, INPUT_OUTPUT);
  ADD_SLOT(long, scratch_particles, INPUT, 262144,
           DocString{"Maximum number of particles in the temporary buffer used to reorder cells (cells are reordered "
                     "in several passes if needed)"});
  ADD_SLOT(bool, verify, INPUT, false,
           DocString{"Debug : compares particle order and sub grid offsets with the result of rebuild_amr, computed "
                     "on the host"});
  ADD_SLOT(Scratch, rebuild_amr_gpu_scratch, PRIVATE);

 public:
  inline std::string documentation() const override final {
    return R"EOF(
Same as rebuild_amr, GPU version : builds cell sub grids and sorts particles of each cell by sub cell.
- particle positions are read and particles are reordered by GPU kernels (OpenMP when no GPU is available) : the host
  never reads particle data,
- same result as rebuild_amr : same sub grids, same particle order (stable sort by sub cell),
- only cells whose particle order changes are rewritten.
)EOF";
  }

  inline void execute() override final {
    using namespace amr_gpu;
    GridT& g = *grid;
    AmrGrid& amr_grid = *amr;
    Scratch& s = *rebuild_amr_gpu_scratch;
    const size_t n_cells = g.number_of_cells();
    const IJK dims = g.dimension();
    CellParticles* cells = g.cells();
    const double density = *sub_grid_density;
    ssize_t subres = 1;
    switch (*enforced_ordering) {
      case 2:
        subres = 2;
        break;
      case 3:
        subres = 3;
        break;
      case 4:
        subres = 4;
        break;
      default:
        subres = 1;
        break;
    }
    const uint64_t subres3 = subres * subres * subres;

    // 1. sub grid resolution of each cell and sub grid offsets (host, only cell sizes are read)
    s.m_side.resize(n_cells);
    auto& sub_grid_start = amr_grid.m_sub_grid_start;
    sub_grid_start.resize(n_cells + 1);
    sub_grid_start[0] = 0;
    int min_res = 65535, max_res = 0;
#pragma omp parallel for schedule(static) reduction(min : min_res) reduction(max : max_res)
    for (size_t c = 0; c < n_cells; c++) {
      const size_t side = sub_grid_size(cells[c].size(), density);
      s.m_side[c] = static_cast<uint32_t>(side);
      min_res = std::min(min_res, int(side));
      max_res = std::max(max_res, int(side));
    }
    for (size_t c = 0; c < n_cells; c++) {
      const size_t side = s.m_side[c];
      const size_t grid_size = (side > 0) ? side * side * side - 1 : 0;
      sub_grid_start[c + 1] = sub_grid_start[c] + grid_size;
    }
    amr_grid.m_sub_grid_cells.resize(sub_grid_start[n_cells]);
    amr_grid.m_z_curve = false;

    // 2. cells to sort : non empty cells having sub cells (all non empty cells if subres > 1)
    s.m_work.clear();
    uint64_t n_keys = 0, n_counts = 0;
    for (size_t c = 0; c < n_cells; c++) {
      const size_t n = cells[c].size();
      const size_t side = s.m_side[c];
      if (n == 0 || (side < 2 && subres == 1)) continue;
      AmrWorkCell wc;
      wc.particle_offset = n_keys;
      wc.count_offset = n_counts;
      wc.sg_start = sub_grid_start[c];
      wc.cell = static_cast<uint32_t>(c);
      wc.side = static_cast<uint32_t>(side);
      s.m_work.push_back(wc);
      n_keys += n;
      n_counts += side * side * side * subres3;
    }
    const size_t n_work = s.m_work.size();
    std::vector<uint64_t> expected_ids;
    std::vector<uint32_t> expected_offsets;
    if (*verify) host_reference(g, s, subres, expected_ids, expected_offsets);

    // 3. sort keys and destinations
    size_t n_permuted = 0, n_batches = 0;
    if (n_work > 0) {
      grow(s.m_keys, n_keys);
      grow(s.m_dest, n_keys);
      grow(s.m_counts, n_counts);
      grow(s.m_permuted, n_work);
      AmrSortFunctor<CellParticles*> sort_func = {cells,
                                                  s.m_work.data(),
                                                  s.m_keys.data(),
                                                  s.m_dest.data(),
                                                  s.m_counts.data(),
                                                  amr_grid.m_sub_grid_cells.data(),
                                                  s.m_permuted.data(),
                                                  dims,
                                                  g.offset(),
                                                  g.origin(),
                                                  g.cell_size(),
                                                  subres};
      onika::parallel::BlockParallelForOptions opts = {};
      opts.enable_gpu = true;
      onika::parallel::block_parallel_for(n_work, sort_func, parallel_execution_context("amr_sort"), opts);

      // 4. reorder cells whose particle order changes, by batches limited to scratch_particles particles
      s.m_perm.clear();
      s.m_batch_begin.clear();
      const uint64_t max_tmp = std::max<long>(*scratch_particles, 1);
      uint64_t tmp_size = 0, batch_size = 0;
      for (size_t w = 0; w < n_work; w++) {
        if (s.m_permuted[w] == 0) continue;
        const uint64_t n = cells[s.m_work[w].cell].size();
        if (s.m_batch_begin.empty() || (batch_size > 0 && batch_size + n > max_tmp)) {
          s.m_batch_begin.push_back(s.m_perm.size());
          batch_size = 0;
        }
        AmrPermutedCell pc;
        pc.particle_offset = s.m_work[w].particle_offset;
        pc.tmp_offset = batch_size;
        pc.cell = s.m_work[w].cell;
        s.m_perm.push_back(pc);
        batch_size += n;
        tmp_size = std::max(tmp_size, batch_size);
      }
      n_permuted = s.m_perm.size();
      n_batches = s.m_batch_begin.size();
      s.m_batch_begin.push_back(n_permuted);
      if (n_permuted > 0) {
        grow(s.m_tmp, tmp_size);
        for (size_t b = 0; b < n_batches; b++) {
          const size_t begin = s.m_batch_begin[b], end = s.m_batch_begin[b + 1];
          AmrPermuteFunctor<CellParticles*, ParticleTuple> perm_func = {cells, s.m_perm.data() + begin, s.m_dest.data(),
                                                                        s.m_tmp.data()};
          onika::parallel::block_parallel_for(end - begin, perm_func, parallel_execution_context("amr_permute"), opts);
        }
      }
    }

    ldbg << name() << ": AMR resolution " << (n_cells > 0 ? min_res : 0) << " - " << max_res
         << ", sub grid cells=" << amr_grid.m_sub_grid_cells.size() << ", sorted cells=" << n_work
         << ", reordered cells=" << n_permuted << " (" << n_batches << " pass(es))" << std::endl;

    if (*verify) check_against_reference(g, s, expected_ids, expected_offsets);
  }

 private:
  // rebuild_amr's result (particle order as particle ids, sub grid offsets) for the cells to sort, computed on the
  // host before sorting
  inline void host_reference(GridT& g, const Scratch& s, ssize_t subres, std::vector<uint64_t>& ids,
                             std::vector<uint32_t>& offsets) {
    if constexpr (CellParticles::has_field(::exanb::field::id)) {
      CellParticles* cells = g.cells();
      const IJK dims = g.dimension();
      const size_t n_work = s.m_work.size();
      size_t n_ids = 0, n_offsets = 0;
      for (size_t w = 0; w < n_work; w++) {
        const size_t side = s.m_work[w].side;
        n_ids += cells[s.m_work[w].cell].size();
        n_offsets += side * side * side - 1;
      }
      ids.assign(n_ids, 0);
      offsets.assign(n_offsets, 0);
      size_t id_pos = 0, offset_pos = 0;
      std::vector<uint32_t> keys, order;
      for (size_t w = 0; w < n_work; w++) {
        const size_t c = s.m_work[w].cell;
        const ssize_t side = s.m_work[w].side;
        const size_t n = cells[c].size();
        const IJK loc = grid_index_to_ijk(dims, c);
        keys.resize(n);
        order.resize(n);
        for (size_t p = 0; p < n; p++) {
          const Vec3d r = g.particle_pcoord(loc, Vec3d{cells[c][::exanb::field::rx][p], cells[c][::exanb::field::ry][p],
                                                       cells[c][::exanb::field::rz][p]});
          keys[p] = amr_gpu::sub_cell_index(r, side, subres);
        }
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return keys[a] < keys[b]; });
        for (size_t p = 0; p < n; p++) ids[id_pos + p] = cells[c][::exanb::field::id][order[p]];
        // end of each low resolution sub cell
        const size_t subres3 = subres * subres * subres;
        const size_t sgsize = side * side * side - 1;
        for (size_t k = 0; k < sgsize; k++) {
          const uint32_t last_key = static_cast<uint32_t>((k + 1) * subres3 - 1);
          offsets[offset_pos + k] =
              static_cast<uint32_t>(std::upper_bound(order.begin(), order.end(), last_key,
                                                     [&](uint32_t key, uint32_t a) { return key < keys[a]; }) -
                                    order.begin());
        }
        id_pos += n;
        offset_pos += sgsize;
      }
    }
  }

  inline void check_against_reference(GridT& g, const Scratch& s, const std::vector<uint64_t>& ids,
                                      const std::vector<uint32_t>& offsets) {
    if constexpr (CellParticles::has_field(::exanb::field::id)) {
      CellParticles* cells = g.cells();
      const auto& sub_grid_cells = (*amr).m_sub_grid_cells;
      size_t id_pos = 0, offset_pos = 0, bad_order = 0, bad_offsets = 0;
      for (size_t w = 0; w < s.m_work.size(); w++) {
        const size_t c = s.m_work[w].cell;
        const size_t side = s.m_work[w].side;
        const size_t n = cells[c].size();
        for (size_t p = 0; p < n; p++) {
          if (uint64_t(cells[c][::exanb::field::id][p]) != ids[id_pos + p]) ++bad_order;
        }
        const size_t sgsize = side * side * side - 1;
        for (size_t k = 0; k < sgsize; k++) {
          if (sub_grid_cells[s.m_work[w].sg_start + k] != offsets[offset_pos + k]) ++bad_offsets;
        }
        id_pos += n;
        offset_pos += sgsize;
      }
      lout << name() << " verify: particles=" << id_pos << ", misplaced=" << bad_order
           << ", sub grid offsets=" << offset_pos << ", wrong offsets=" << bad_offsets << std::endl;
      if (bad_order > 0 || bad_offsets > 0) fatal_error() << name() << ": result differs from rebuild_amr" << std::endl;
    }
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(rebuild_amr_gpu) {
  OperatorNodeFactory::instance()->register_factory("rebuild_amr_gpu", make_grid_variant_operator<RebuildAmrGPU>);
}
}  // namespace exaDEM

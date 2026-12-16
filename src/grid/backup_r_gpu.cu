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
#include <cstdlib>
#include <onika/cuda/cuda.h>
#include <onika/cuda/stl_adaptors.h>
#include <onika/parallel/block_parallel_for.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>
#include <exanb/core/domain.h>
#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <onika/math/basic_types.h>

// backup_r.h relies on Mat3d being already declared
#include <exanb/core/backup_r.h>

namespace exaDEM {
using namespace exanb;

/*
 * One block per inner cell : encodes the positions of the cell's particles, relative to the cell origin, into the
 * cell's backup buffer. Same encoding as backup_r (encode_double_u32).
 */
template <class CellsT>
struct BackupPositionsFunctor {
  CellsT m_cells = nullptr;
  PositionBackupData::CellPositionBackupVector* m_backup = nullptr;
  IJK m_dims = {0, 0, 0};
  IJK m_inner_dims = {0, 0, 0};
  ssize_t m_ghost_layers = 0;
  IJK m_offset = {0, 0, 0};
  Vec3d m_origin = {0.0, 0.0, 0.0};
  double m_cell_size = 0.0;

  ONIKA_HOST_DEVICE_FUNC inline void operator()(uint64_t b) const {
    const IJK inner = grid_index_to_ijk(m_inner_dims, b);
    const IJK loc = {inner.i + m_ghost_layers, inner.j + m_ghost_layers, inner.k + m_ghost_layers};
    const size_t cell_i = grid_ijk_to_index(m_dims, loc);
    const size_t n = m_cells[cell_i].size();
    const Vec3d cell_origin = m_origin + ((m_offset + loc) * m_cell_size);  // Grid::cell_position(loc)
    const double* __restrict__ rx = m_cells[cell_i][::exanb::field::rx];
    const double* __restrict__ ry = m_cells[cell_i][::exanb::field::ry];
    const double* __restrict__ rz = m_cells[cell_i][::exanb::field::rz];
    uint32_t* __restrict__ rb = onika::cuda::vector_data(m_backup[cell_i]);
    for (size_t j = ONIKA_CU_THREAD_IDX; j < n; j += ONIKA_CU_BLOCK_SIZE) {
      rb[j * 3 + 0] = encode_double_u32(rx[j], cell_origin.x, m_cell_size);
      rb[j * 3 + 1] = encode_double_u32(ry[j], cell_origin.y, m_cell_size);
      rb[j * 3 + 2] = encode_double_u32(rz[j], cell_origin.z, m_cell_size);
    }
  }
};
}  // namespace exaDEM

namespace onika {
namespace parallel {
template <class CellsT>
struct BlockParallelForFunctorTraits<exaDEM::BackupPositionsFunctor<CellsT>> {
  static inline constexpr bool CudaCompatible = true;
};
}  // namespace parallel
}  // namespace onika

namespace exaDEM {

template <class GridT>
class PositionBackupGPU : public OperatorNode {
  using CellParticles = typename GridT::CellParticles;

  ADD_SLOT(GridT, grid, INPUT);
  ADD_SLOT(Domain, domain, INPUT);
  ADD_SLOT(PositionBackupData, backup_r, INPUT_OUTPUT);
  ADD_SLOT(bool, verify, INPUT, false,
           DocString{"Debug : recomputes the backup on the host (as backup_r does) and reports differences"});

 public:
  inline std::string documentation() const override final {
    return R"EOF(
Same as backup_r (positions backup read by particle_displ_over), GPU version :
- positions are encoded by a GPU kernel (OpenMP when no GPU is available) : the host never reads particle data,
- per cell buffers are kept from one call to the next instead of being freed and reallocated (with managed memory,
  backup_r does one cudaFree and one cudaMallocManaged per cell at each call) : a buffer is reallocated only when its
  cell grows beyond the buffer capacity.
Result is the same as backup_r : one buffer per cell, 3 values per particle in inner cells, empty for ghost cells.
)EOF";
  }

  inline void execute() override final {
    GridT& g = *grid;
    PositionBackupData& bk = *backup_r;
    const IJK dims = g.dimension();
    const ssize_t gl = g.ghost_layers();
    const size_t n_cells = g.number_of_cells();
    const IJK inner_dims = dims - 2 * gl;
    const size_t n_inner_cells = (inner_dims.i > 0 && inner_dims.j > 0 && inner_dims.k > 0)
                                     ? size_t(inner_dims.i) * size_t(inner_dims.j) * size_t(inner_dims.k)
                                     : 0;
    CellParticles* cells = g.cells();

    bk.m_xform = domain->xform();

    // buffers sizing, on the host : only cell sizes are read. Buffers are kept (no clear), so that cells whose
    // particle count did not grow beyond their buffer capacity cause no allocation.
    bk.m_data.resize(n_cells);
    PositionBackupData::CellPositionBackupVector* backup = bk.m_data.data();
    size_t n_realloc = 0;
#pragma omp parallel for schedule(static) reduction(+ : n_realloc)
    for (size_t c = 0; c < n_cells; c++) {
      const IJK loc = grid_index_to_ijk(dims, c);
      const bool inner = loc.i >= gl && loc.i < dims.i - gl && loc.j >= gl && loc.j < dims.j - gl && loc.k >= gl &&
                         loc.k < dims.k - gl;
      const size_t n = inner ? 3 * cells[c].size() : 0;
      auto& v = backup[c];
      if (n > v.capacity()) {
        // previous content is useless : drop it first, so that growing copies nothing
        v.clear();
        v.reserve(n + std::max<size_t>(n / 4, 12));  // margin : the next small growth doesn't reallocate
        ++n_realloc;
      }
      v.resize(n);
    }

    // positions encoding : one block per inner cell, on the GPU when available
    if (n_inner_cells > 0) {
      BackupPositionsFunctor<CellParticles*> func = {cells,       backup,     dims,       inner_dims,
                                                     ssize_t(gl), g.offset(), g.origin(), g.cell_size()};
      onika::parallel::BlockParallelForOptions opts = {};
      opts.enable_gpu = true;
      onika::parallel::block_parallel_for(n_inner_cells, func, parallel_execution_context("backup_r"), opts);
    }

    ldbg << name() << ": cells=" << n_cells << ", inner cells=" << n_inner_cells
         << ", reallocated buffers=" << n_realloc << std::endl;

    if (*verify) verify_backup(g, bk);
  }

 private:
  // recomputes the backup exactly as backup_r does and compares
  inline void verify_backup(GridT& g, const PositionBackupData& bk) {
    const IJK dims = g.dimension();
    const ssize_t gl = g.ghost_layers();
    const double cell_size = g.cell_size();
    CellParticles* cells = g.cells();
    size_t n_values = 0, n_diff = 0, n_bad_size = 0;
    int64_t max_diff = 0;
#pragma omp parallel for schedule(static) reduction(+ : n_values, n_diff, n_bad_size) reduction(max : max_diff)
    for (size_t c = 0; c < g.number_of_cells(); c++) {
      const IJK loc = grid_index_to_ijk(dims, c);
      const bool inner = loc.i >= gl && loc.i < dims.i - gl && loc.j >= gl && loc.j < dims.j - gl && loc.k >= gl &&
                         loc.k < dims.k - gl;
      const size_t n = inner ? cells[c].size() : 0;
      const auto& v = bk.m_data[c];
      if (v.size() != 3 * n) {
        ++n_bad_size;
        continue;
      }
      const Vec3d cell_origin = g.cell_position(loc);
      const double* rx = cells[c][::exanb::field::rx];
      const double* ry = cells[c][::exanb::field::ry];
      const double* rz = cells[c][::exanb::field::rz];
      for (size_t j = 0; j < n; j++) {
        const uint32_t ref[3] = {encode_double_u32(rx[j], cell_origin.x, cell_size),
                                 encode_double_u32(ry[j], cell_origin.y, cell_size),
                                 encode_double_u32(rz[j], cell_origin.z, cell_size)};
        for (int k = 0; k < 3; k++) {
          const int64_t d = std::llabs(int64_t(v[j * 3 + k]) - int64_t(ref[k]));
          if (d != 0) ++n_diff;
          max_diff = std::max(max_diff, d);
        }
        n_values += 3;
      }
    }
    lout << name() << " verify: values=" << n_values << ", different=" << n_diff << ", max difference=" << max_diff
         << ", bad buffer sizes=" << n_bad_size << std::endl;
    if (n_bad_size > 0 || max_diff > 1) {
      fatal_error() << name() << ": backup differs from backup_r" << std::endl;
    }
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(backup_r_gpu) {
  OperatorNodeFactory::instance()->register_factory("backup_r_gpu", make_grid_variant_operator<PositionBackupGPU>);
}
}  // namespace exaDEM

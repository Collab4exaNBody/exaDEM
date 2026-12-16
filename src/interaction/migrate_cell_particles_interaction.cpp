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

#include <exanb/extra_storage/migrate_cell_particles_es.hpp>
#include <exaDEM/interaction/grid_cell_interaction.hpp>
#include <limits>

namespace exaDEM {
using namespace exanb;

/*
 * Extra storage migration helper, fixing exanb::ExtraDynamicDataStorageMigrationHelper::append_data_stream : the
 * exaNBody version returns early when a received stream holds no item ("if( n_particles == 0 || n_items == 0 )"),
 * so particles received without any interaction get no extra storage info, and their cell ends up with more particles
 * than infos. Only append_data_stream is redefined, everything else comes from the exaNBody helper.
 */
template <typename ItemType>
struct ExtraDynamicDataStorageMigrationHelperFixed : public exanb::ExtraDynamicDataStorageMigrationHelper<ItemType> {
  using Base = exanb::ExtraDynamicDataStorageMigrationHelper<ItemType>;
  using UIntType = typename Base::UIntType;
  using NullParticleIdFunc = typename Base::NullParticleIdFunc;

  template <class CellIndexFuncT, class CellLockFuncT, class CellUnlockFuncT,
            class ParticleIdFuncT = NullParticleIdFunc>
  inline void append_data_stream(const void* datav, size_t data_bytes, size_t part_seq_len,
                                 CellIndexFuncT cell_index_func, CellLockFuncT cell_lock_func,
                                 CellUnlockFuncT cell_unlock_func, ParticleIdFuncT particle_id_func = {}) {
    (void)data_bytes;
    (void)particle_id_func;
    const uint8_t* dataw = (const uint8_t*)datav;

    // decode header
    const UIntType* const __restrict__ buff = (const UIntType*)(datav);
    const UIntType n_particles = buff[0];
    assert(part_seq_len == n_particles);
    (void)part_seq_len;

    // fix : infos are appended even if no particle of the stream holds an item
    if (n_particles == 0 || this->m_cell_extra_data.empty()) return;

    constexpr size_t no_cell = std::numeric_limits<size_t>::max();
    size_t cur_cell = no_cell;
    size_t cur_cell_start_p = 0;
    size_t p = 0;
    // consecutive particles going to the same cell are appended at once
    for (p = 0; p < n_particles; p++) {
      const size_t cell_index = cell_index_func(p);
      if (cell_index != cur_cell) {
        if (cur_cell != no_cell) {
          assert(cur_cell_start_p < p);
          this->m_cell_extra_data[cur_cell].append_data_stream_range(dataw, cur_cell_start_p, p);
          cell_unlock_func(cur_cell);
        }
        cur_cell = cell_index;
        cell_lock_func(cur_cell);
        cur_cell_start_p = p;
      }
    }
    if (cur_cell != no_cell) {
      this->m_cell_extra_data[cur_cell].append_data_stream_range(dataw, cur_cell_start_p, p);
      cell_unlock_func(cur_cell);
    }
  }
};

/*
 * Same operator as exanb::MigrateCellParticlesES, using the fixed extra storage migration helper.
 */
template <class GridT, class ESType, class CellValueMergeOperatorT = exanb::UpdateValueAdd>
class MigrateCellParticlesInteraction : public OperatorNode {
  using CellParticles = typename GridT::CellParticles;
  using ParticleTuple = typename CellParticles::TupleValueType;
  using ParticleBuffer = std::vector<ParticleTuple>;
  using MergeOp = CellValueMergeOperatorT;

  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(long, mpi_tag, INPUT, 0);
  ADD_SLOT(MergeOp, merge_func, INPUT, MergeOp{});

  ADD_SLOT(GridBlock, lb_block, INPUT, REQUIRED);
  ADD_SLOT(double, ghost_dist, INPUT, REQUIRED);
  ADD_SLOT(Domain, domain, INPUT, REQUIRED);
  ADD_SLOT(GridT, grid, INPUT_OUTPUT);

  // optional particles "outside the box", not in the grid. (possibly due to move_particles operator)
  // it is in/out because elements of this array may be swapped (order changed), though it will contain the same
  // element after operation
  ADD_SLOT(ParticleBuffer, otb_particles, INPUT_OUTPUT, DocString{"Particles outside of local processor's grid"});

  // MPI buffer size for exchanges
  ADD_SLOT(long, buffer_size, INPUT, 100000,
           DocString{"Performance tuning parameter. Size of send/receive buffers in number of particles"});

  // threshold, in number of particles, above which a task is generated to copy cell content to send buffer
  ADD_SLOT(long, copy_task_threshold, INPUT, 256,
           DocString{"Performance tuning parameter. Number of particles in a cell above which an asynchronous OpenMP "
                     "task is created to pack particles to send buffer"});

  // number of receive buffers per peer process. if negative, interpreted as -N * mpi_processes
  ADD_SLOT(long, extra_receive_buffers, INPUT, -1,
           DocString{"Performance tuning parameter. Number of extraneous receive buffers allocated allowing for "
                     "asynchronous (OpenMP task) particle unpacking. A negative value n is interpereted as "
                     "-n*NbMpiProcs"});

  // optional : set to true to force complete destruction and creation of the grid even when lb_block hasn't changed
  ADD_SLOT(bool, force_lb_change, INPUT, false,
           DocString{"Force particle packing/unpacking to and from send buffers even if a load balancing has not been "
                     "triggered"});

  // optional per cell set of scalar values
  ADD_SLOT(GridCellValues, grid_cell_values, INPUT_OUTPUT, OPTIONAL);
  ADD_SLOT(GridExtraDynamicDataStorageT<ESType>, ges, INPUT_OUTPUT, DocString{"ES list"});
  ADD_SLOT(ExtraDynamicDataStorageCellMoveBufferT<ESType>, bes, INPUT_OUTPUT,
           ExtraDynamicDataStorageCellMoveBufferT<ESType>{}, DocString{"es of particles moving outside the box"});

 public:
  inline std::string documentation() const override final {
    return R"EOF(
migrate_cell_particles does 2 things :
1. it repartitions the data accross mpi processes, as described by lb_block.
2. it reserves space for ghost particles, but do not populate ghost cells with particles.
The ghost layer thickness (in number of cells) depends on ghost_dist.
inputs from different mpi process may have overlapping cells (but no duplicate particles).
the result grids (of every mpi processes) never have overlapping cells.
the ghost cells are always empty after this operator.
Extra storage (interactions) of particles is migrated with them.
)EOF";
  }

  inline void execute() override final {
    const long cptask_threshold = *copy_task_threshold;
    const int comm_tag = *mpi_tag;
    MPI_Comm comm = *mpi;
    const MergeOp& merge = *merge_func;
    GridBlock out_block = *lb_block;
    size_t comm_buffer_size = *buffer_size;
    const long n_extra_receive_buffers = *extra_receive_buffers;
    bool lb_change = *force_lb_change;
    ParticleBuffer& otb = *otb_particles;
    const Domain& dom = *domain;
    GridT& g = *grid;
    const double max_nbh_dist = *ghost_dist;

    GridCellValues* grid_cell_values_ptr = nullptr;
    if (grid_cell_values.has_value()) grid_cell_values_ptr = &(*grid_cell_values);

    auto& optional_buffer = *bes;
    auto& optional_data = ges->m_data;
    ExtraDynamicDataStorageMigrationHelperFixed<ESType> optional_helper = {{optional_data, optional_buffer}};

    assert(bes->check());
    exanb::MigrateCellParticlesImpl<GridT, CellValueMergeOperatorT>::migrate_cell_particles(
        ldbg, cptask_threshold, comm_tag, comm, merge, out_block, comm_buffer_size, n_extra_receive_buffers, lb_change,
        otb, dom, g, max_nbh_dist, grid_cell_values_ptr, optional_helper);
  }
};

// helper template to avoid bug in older g++ compilers
template <class GridT>
using MigrateCellParticlesInteractionTmpl = MigrateCellParticlesInteraction<GridT, exaDEM::PlaceholderInteraction>;

// === register factory ===
ONIKA_AUTORUN_INIT(migrate_cell_particles_interaction) {
  OperatorNodeFactory::instance()->register_factory("migrate_cell_particles_interaction",
                                                    make_grid_variant_operator<MigrateCellParticlesInteractionTmpl>);
}
}  // namespace exaDEM

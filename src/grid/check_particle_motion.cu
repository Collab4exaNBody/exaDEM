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
#include <mpi.h>
#include <cstring>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>
#include <exanb/core/domain.h>
#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/extra_storage/dynamic_data_storage.hpp>
#include <exaDEM/interaction/placeholder_interaction.hpp>

namespace exaDEM {
using namespace exanb;

/*
 * Debug/validation operator for particle motion (move/migrate) operators. Checks, for every inner cell :
 * - particles are inside their cell (with the grid epsilon),
 * - extra storage (interaction history) is consistent with particle data : one info per particle, same particle id,
 *   contiguous offsets, and every interaction of a particle refers to this particle.
 * Prints global counters (number of particles, sum of ids) to check particle conservation across ranks.
 */
template <class GridT>
class CheckParticleMotion : public OperatorNode {
  using GridES = GridExtraDynamicDataStorageT<PlaceholderInteraction>;
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(Domain, domain, INPUT, REQUIRED);
  ADD_SLOT(GridT, grid, INPUT, REQUIRED);
  ADD_SLOT(GridES, ges, INPUT, OPTIONAL);
  ADD_SLOT(bool, abort_on_error, INPUT, true);
  ADD_SLOT(bool, verbose, INPUT, true);

 public:
  inline std::string documentation() const override final {
    return R"EOF(Checks particles location and extra storage consistency after particles motion (debug purpose).)EOF";
  }

  inline void execute() override final {
    const auto& g = *grid;
    const size_t n_cells = g.number_of_cells();
    const auto* cells = g.cells();
    const IJK dims = g.dimension();
    const ssize_t gl = g.ghost_layers();
    const double eps2 = g.epsilon_cell_size2();
    const bool check_es = ges.has_value() && ges->m_data.size() == n_cells && n_cells > 0;

    unsigned long long n_particles = 0, id_sum = 0, id_sum2 = 0;
    unsigned long long bad_location = 0, bad_es_size = 0, bad_es_pid = 0, bad_es_offset = 0, bad_item_owner = 0;
    unsigned long long n_items = 0, n_infos = 0;
    unsigned long long order_hash = 0, value_hash = 0;  // order dependent / order independent hashes (debug)
    auto mix = [](uint64_t x) -> uint64_t {  // splitmix64 finalizer
      x += 0x9e3779b97f4a7c15ull;
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
      return x ^ (x >> 31);
    };
    auto bits = [](double d) -> uint64_t {
      uint64_t u;
      std::memcpy(&u, &d, sizeof(u));
      return u;
    };

#pragma omp parallel for schedule(dynamic) reduction(+ : n_particles, id_sum, id_sum2, bad_location, bad_es_size, \
                                                         bad_es_pid, bad_es_offset, bad_item_owner, n_items, n_infos, \
                                                         order_hash, value_hash)
    for (size_t c = 0; c < n_cells; c++) {
      const IJK loc = grid_index_to_ijk(dims, c);
      if (inside_grid_shell(dims, 0, gl, loc)) continue;  // ghost cell
      const size_t n = cells[c].size();
      const AABB bounds = g.cell_bounds(loc);
      const auto* rx = cells[c][field::rx];
      const auto* ry = cells[c][field::ry];
      const auto* rz = cells[c][field::rz];
      const auto* ids = cells[c][field::id];
      const auto* vx = cells[c][field::vx];
      const auto* vy = cells[c][field::vy];
      const auto* vz = cells[c][field::vz];
      for (size_t p = 0; p < n; p++) {
        if (min_distance2_between(Vec3d{rx[p], ry[p], rz[p]}, bounds) >= eps2) ++bad_location;
        order_hash += mix(ids[p] ^ (uint64_t(c) << 40) ^ (uint64_t(p) << 20));
        value_hash += mix(bits(rx[p]) ^ mix(bits(ry[p]) ^ mix(bits(rz[p]) ^ mix(bits(vx[p]) ^ mix(bits(vy[p]) ^ mix(bits(vz[p])))))));
        id_sum += ids[p];
        id_sum2 += static_cast<unsigned long long>(ids[p]) * static_cast<unsigned long long>(ids[p]);
      }
      n_particles += n;
      if (!check_es) continue;
      const auto& es = ges->m_data[c];
      n_infos += es.m_info.size();
      if (es.m_info.size() != n) {
        ++bad_es_size;
        if (*verbose && es.m_info.size() > 0) {  // an uninitialized extra storage (no info at all) is reported below
          int rank = 0;
          MPI_Comm_rank(*mpi, &rank);
          std::printf(
              "check_particle_motion: P%d cell #%zu (%zd,%zd,%zd) has %zu particles and %zu extra storage infos\n",
              rank, c, loc.i, loc.j, loc.k, n, es.m_info.size());
        }
        continue;
      }
      uint64_t offset = 0;
      for (size_t p = 0; p < n; p++) {
        const auto& info = es.m_info[p];
        if (info.pid != ids[p]) ++bad_es_pid;
        if (info.offset != offset) ++bad_es_offset;
        offset += info.size;
        if (info.offset + info.size <= es.m_data.size()) {
          for (size_t i = info.offset; i < info.offset + info.size; i++) {
            auto item = es.m_data[i];
            if (item.pair_.pi_.id_ != ids[p] && item.pair_.pj_.id_ != ids[p]) ++bad_item_owner;
          }
        }
        n_items += info.size;
      }
      if (offset != es.m_data.size()) ++bad_es_offset;
    }

    unsigned long long local[13] = {n_particles, id_sum,        id_sum2,        bad_location, bad_es_size,
                                    bad_es_pid,  bad_es_offset, bad_item_owner, n_items,      check_es ? 0ull : 1ull,
                                    n_infos,     order_hash,    value_hash};
    unsigned long long global[13] = {};
    MPI_Allreduce(local, global, 13, MPI_UNSIGNED_LONG_LONG, MPI_SUM, *mpi);
    if (global[10] == 0) {
      global[4] = 0;  // extra storage not initialized yet (no particle information on any rank)
    }
    const unsigned long long n_errors = global[3] + global[4] + global[5] + global[6] + global[7];
    if (*verbose || n_errors > 0) {
      lout << "check_particle_motion: particles=" << global[0] << " id_sum=" << global[1] << " id_sum2=" << global[2]
           << " items=" << global[8] << " | bad_location=" << global[3] << " bad_es_size=" << global[4]
           << " bad_es_pid=" << global[5] << " bad_es_offset=" << global[6] << " bad_item_owner=" << global[7]
           << " ranks_without_es=" << global[9] << " order_hash=" << std::hex << global[11]
           << " value_hash=" << global[12] << std::dec << std::endl;
    }
    if (n_errors > 0 && *abort_on_error) {
      fatal_error() << "check_particle_motion: " << n_errors << " error(s) detected" << std::endl;
    }
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(check_particle_motion) {
  OperatorNodeFactory::instance()->register_factory("check_particle_motion",
                                                    make_grid_variant_operator<CheckParticleMotion>);
}
}  // namespace exaDEM

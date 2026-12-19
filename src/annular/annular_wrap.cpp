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
#include <onika/scg/operator.h>
#include <onika/scg/operator_slot.h>
#include <onika/scg/operator_factory.h>
#include <onika/log.h>
#include <onika/mpi/all_reduce_multi.h>

#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>

#include <exaDEM/annular/annular_boundary.hpp>
#include <exaDEM/interaction/grid_cell_interaction.hpp>
#include <exaDEM/interaction/interaction.hpp>
#include <exaDEM/interaction/inner_bond_interaction.hpp>
#include <exaDEM/interaction/interaction_manager.hpp>
#include <exaDEM/interaction/placeholder_interaction.hpp>

#include <mpi.h>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace exaDEM {
using namespace exanb;

namespace {
struct AnnularWrapped {
  uint64_t id;
  int64_t turn;  // +1: rotated by +angle, -1: rotated by -angle
};

/** @brief A bond moved to another owner particle: target id and the interaction itself. */
struct AnnularMovedBond {
  uint64_t owner_id;
  PlaceholderInteraction item;
};

template <typename T>
std::vector<T> allgather_bytes(MPI_Comm comm, const std::vector<T>& local) {
  int nranks = 1;
  MPI_Comm_size(comm, &nranks);
  int n = int(local.size() * sizeof(T));
  std::vector<int> counts(nranks), displs(nranks, 0);
  MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
  size_t total = 0;
  for (int r = 0; r < nranks; r++) {
    displs[r] = int(total);
    total += counts[r];
  }
  std::vector<T> all(total / sizeof(T));
  MPI_Allgatherv(local.data(), n, MPI_BYTE, all.data(), counts.data(), displs.data(), MPI_BYTE, comm);
  return all;
}

/** @brief Rewrites the interaction storage of a cell: removes the flagged items and appends new ones. */
template <typename StorageT>
void rebuild_cell_storage(StorageT& storage, const std::vector<char>& removed,
                          const std::vector<std::pair<size_t, PlaceholderInteraction>>& added) {
  InteractionManager manager;
  manager.reset(storage.m_info.size());
  for (size_t p = 0; p < storage.m_info.size(); p++) {
    const auto& info = storage.m_info[p];
    for (size_t k = info.offset; k < info.offset + info.size; k++) {
      if (removed.empty() || !removed[k]) {
        manager.list_[p].push_back(storage.m_data[k]);
      }
    }
  }
  for (const auto& [p, item] : added) {
    manager.list_[p].push_back(item);
  }
  manager.update_extra_storage<false>(storage);
}

/** @brief Rotates the friction and moment of the contacts owned by particle p. */
template <typename StorageT>
void rotate_particle_interactions(StorageT& storage, size_t p, const AnnularBoundary::Rotation& R) {
  if (p >= storage.m_info.size()) {
    return;
  }
  const auto& info = storage.m_info[p];
  for (size_t k = info.offset; k < info.offset + info.size; k++) {
    auto& item = storage.m_data[k];
    if (item.type() < InteractionTypeId::NTypesParticleParticle) {
      auto& I = item.template as<Interaction>();
      I[attr::friction] = R.vec(I[attr::friction]);
      I[attr::moment] = R.vec(I[attr::moment]);
    }
  }
}
}  // namespace

template <typename GridT,
          class = AssertGridHasFields<GridT, field::_rx, field::_ry, field::_rz, field::_vx, field::_vy, field::_vz,
                                      field::_fx, field::_fy, field::_fz, field::_orient, field::_vrot, field::_mom>>
class AnnularWrapNode : public OperatorNode {
  using ParticleTuple = typename GridT::CellParticles::TupleValueType;

  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(GridT, grid, INPUT_OUTPUT, REQUIRED);
  ADD_SLOT(AnnularBoundary, annular_bc, INPUT, REQUIRED);
  ADD_SLOT(GridCellParticleInteraction, ges, INPUT_OUTPUT, OPTIONAL, DocString{"Interaction list"});

 public:
  inline std::string documentation() const final {
    return R"EOF(
Brings back into the annular sector the particles that left it: a particle below the angle 0 edge is rotated by
+angle, a particle beyond the `angle` edge by -angle (position, velocity, force, orientation, angular velocity,
moment, stress). The friction and moment of its stored interactions are rotated too.
The unbroken InnerBond interactions (fragmentation) of the wrapped particles are kept: a bond across the seam is
owned by the particle of the angle 0 side, its partner being the ghost (rotated) copy, so the bonds whose
representation changes are rewritten and moved to their new owner, possibly on another MPI process.
Must be called before the particles are moved across cells (move_particles).

YAML example:

  update_particles_full_body:
    - compress_data
    - annular_wrap
    - move_particles_extra_data
)EOF";
  }

  inline void execute() final {
    auto& g = *grid;
    auto* cells = g.cells();
    const AnnularBoundary& bc = *annular_bc;
    const AnnularBoundary::Rotation Rp(bc.angle), Rm(-bc.angle);
    const size_t n_cells = g.number_of_cells();
    const bool has_ges = ges.has_value() && ges->m_data.size() == n_cells;

    std::vector<AnnularWrapped> wrapped;
#pragma omp parallel
    {
      std::vector<AnnularWrapped> local;
#pragma omp for schedule(dynamic)
      for (size_t c = 0; c < n_cells; c++) {
        if (g.is_ghost_cell(c)) {
          continue;
        }
        auto& cell = cells[c];
        for (size_t p = 0; p < cell.size(); p++) {
          const int s = bc.side(Vec3d{cell[field::rx][p], cell[field::ry][p], cell[field::rz][p]});
          if (s == 0) {
            continue;
          }
          const AnnularBoundary::Rotation& R = (s < 0) ? Rp : Rm;
          ParticleTuple tp = cell[p];
          annular_transform_tuple(tp, bc, R, 0.0);
          cell.set_tuple(p, tp);
          local.push_back({cell[field::id][p], s < 0 ? 1 : -1});
          if (has_ges) {
            rotate_particle_interactions(ges->m_data[c], p, R);
          }
        }
      }
#pragma omp critical(annular_wrap_list)
      wrapped.insert(wrapped.end(), local.begin(), local.end());
    }

    ldbg << "annular_wrap: " << wrapped.size() << " particles wrapped" << std::endl;
    if (!has_ges) {
      return;
    }
    const std::vector<AnnularWrapped> all_wrapped = allgather_bytes(*mpi, wrapped);
    if (!all_wrapped.empty()) {
      remap_bonds(all_wrapped, Rp, Rm);
    }
  }

 private:
  /** Rewrites the unbroken InnerBond interactions that involve a wrapped particle. Angles are counted in units of
   * the sector angle, relative to the frame of the old owner: the partner of a seam bond (ghost id) is at +1. */
  void remap_bonds(const std::vector<AnnularWrapped>& all_wrapped, const AnnularBoundary::Rotation& Rp,
                   const AnnularBoundary::Rotation& Rm) {
    auto& g = *grid;
    auto* cells = g.cells();
    const size_t n_cells = g.number_of_cells();
    auto& ges_data = ges->m_data;

    std::unordered_map<uint64_t, int> turn;
    for (const auto& w : all_wrapped) {
      turn[w.id] = int(w.turn);
    }
    auto turn_of = [&turn](uint64_t id) {
      auto it = turn.find(id);
      return it == turn.end() ? 0 : it->second;
    };

    std::vector<AnnularMovedBond> moved;
    size_t n_rewritten = 0, n_invalid = 0;
    for (size_t c = 0; c < n_cells; c++) {
      if (g.is_ghost_cell(c) || ges_data[c].m_data.size() == 0) {
        continue;
      }
      auto& storage = ges_data[c];
      std::vector<char> removed;
      for (size_t k = 0; k < storage.m_data.size(); k++) {
        PlaceholderInteraction& item = storage.m_data[k];
        if (item.type() != InteractionTypeId::InnerBondId || !item.persistent()) {
          continue;
        }
        auto& own = item.pair_.owner();
        auto& par = item.pair_.partner();
        const uint64_t id_o = own.id_ & ~kAnnularGhostIdBit;
        const uint64_t id_p = par.id_ & ~kAnnularGhostIdBit;
        const int t_o = turn_of(id_o), t_p = turn_of(id_p);
        if (t_o == 0 && t_p == 0) {
          continue;
        }
        // angle of the partner, frame of the bond: the lower one, the other end being its ghost
        const int a_p = ((par.id_ & kAnnularGhostIdBit) ? 1 : 0) + t_p;
        const int d = a_p - t_o;
        if (std::abs(d) > 1) {
          ++n_invalid;
          continue;
        }
        const int frame = std::min(t_o, a_p);
        const uint64_t new_owner = d == 0 ? std::min(id_o, id_p) : (d > 0 ? id_o : id_p);
        auto& bond = item.as<InnerBondInteraction>();
        if (frame != 0) {
          const AnnularBoundary::Rotation& R = (frame > 0) ? Rp : Rm;
          bond[attr::friction] = R.vec(bond[attr::friction]);
          bond[attr::tds] = R.vec(bond[attr::tds]);
        }
        own.id_ = id_o | (d < 0 ? kAnnularGhostIdBit : 0);
        par.id_ = id_p | (d > 0 ? kAnnularGhostIdBit : 0);
        ++n_rewritten;
        if (new_owner != id_o) {
          // the owner of a bond stays in i (sub_i is read as the owner's): swap i and j, the friction (force on i)
          // and the tangential displacement (j relative to i) change sign
          std::swap(item.pair_.pi_, item.pair_.pj_);
          bond[attr::friction] = -bond[attr::friction];
          bond[attr::tds] = -bond[attr::tds];
          if (removed.empty()) {
            removed.assign(storage.m_data.size(), 0);
          }
          removed[k] = 1;
          moved.push_back({new_owner, item});
        }
      }
      if (!removed.empty()) {
        rebuild_cell_storage(storage, removed, {});
      }
    }

    const std::vector<AnnularMovedBond> all_moved = allgather_bytes(*mpi, moved);
    size_t n_attached = 0;
    if (!all_moved.empty()) {
      // position of the new owners present on this rank
      constexpr size_t kAbsent = size_t(-1);
      std::unordered_map<uint64_t, std::pair<size_t, size_t>> where;
      for (const auto& m : all_moved) {
        where.emplace(m.owner_id, std::pair{kAbsent, size_t(0)});
      }
      for (size_t c = 0; c < n_cells; c++) {
        if (g.is_ghost_cell(c)) {
          continue;
        }
        const uint64_t* ids = cells[c][field::id];
        for (size_t p = 0; p < cells[c].size(); p++) {
          auto it = where.find(ids[p]);
          if (it != where.end()) {
            it->second = {c, p};
          }
        }
      }
      std::unordered_map<size_t, std::vector<std::pair<size_t, PlaceholderInteraction>>> added;
      for (const auto& m : all_moved) {
        const auto [c, p] = where[m.owner_id];
        if (c == kAbsent) {
          continue;
        }
        PlaceholderInteraction item = m.item;
        item.pair_.owner().cell_ = c;
        item.pair_.owner().p_ = p;
        added[c].push_back({p, item});
        ++n_attached;
      }
      for (auto& [c, items] : added) {
        rebuild_cell_storage(ges_data[c], {}, items);
      }
    }

    onika::mpi::all_reduce_multi(*mpi, MPI_SUM, size_t{}, n_rewritten, n_attached, n_invalid);
    if (n_attached != all_moved.size() || n_invalid > 0) {
      lout << "annular_wrap: WARNING, " << all_moved.size() - n_attached << " moved bonds without owner and "
           << n_invalid << " bonds not representable were left unchanged" << std::endl;
    }
    ldbg << "annular_wrap: " << n_rewritten << " bonds rewritten, " << all_moved.size() << " moved to another owner"
         << std::endl;
  }
};

ONIKA_AUTORUN_INIT(annular_wrap) {
  OperatorNodeFactory::instance()->register_factory("annular_wrap", make_grid_variant_operator<AnnularWrapNode>);
}
}  // namespace exaDEM

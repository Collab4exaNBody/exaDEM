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

// exaNBody
#include <exanb/core/grid_fields.h>

// exaDEM
#include <exaDEM/forcefield/inner_bond_force.hpp>
#include <exaDEM/forcefield/xform_velocity.hpp>
#include <exaDEM/interaction/interaction.hpp>
#include <exaDEM/shape.hpp>
#include <exaDEM/shape_detection.hpp>
#include <exaDEM/atomic.h>
#include <exaDEM/mi300a.h>

#include <tuple>

namespace exaDEM {
namespace polyhedron {
/**
 * @struct inner_bond_law
 * @brief Structure defining contact law interactions for particles (polyhedra).
 */
template <typename XFormT>
struct inner_bond_law {
  XFormT xform;
  /**
   * @brief Default constructor for inner_bond_law struct.
   */
  inner_bond_law() {}

  /**
   * @brief Retrieves the position vector of a particle from a cell.
   *
   * @tparam TMPLC Type of the cell.
   * @param cell Reference to the cell containing particle data.
   * @param p Index of the particle.
   * @return Vec3d Position vector of the particle (transformed).
   */
  template <typename TMPLC>
  ONIKA_HOST_DEVICE_FUNC inline Vec3d get_r(TMPLC& cell, const int p) const {
    Vec3d res = {cell[field::rx][p], cell[field::ry][p], cell[field::rz][p]};
    return xform.transformCoord(res);
  }

  /**
   * @brief Retrieves the velocity vector of a particle from a cell.
   *
   * @tparam TMPLC Type of the cell.
   * @param cell Reference to the cell containing particle data.
   * @param p Index of the particle.
   * @param r Position of the particle (transformed).
   * @return Vec3d Velocity vector of the particle (transformed).
   */
  template <typename TMPLC>
  ONIKA_HOST_DEVICE_FUNC inline Vec3d get_v(TMPLC& cell, const int p, const Vec3d& r) const {
    return transform_vel(xform, Vec3d{cell[field::vx][p], cell[field::vy][p], cell[field::vz][p]}, r);
  }

  /**
   * @brief Operator function for performing interactions between particles (polyhedra).
   *
   * @tparam TMPLC Type of the cells or particles container.
   * @tparam TMPLV Vertex Type container.
   * @tparam TIBFPA Template Inner Bond Force Parameters Accessor.
   * @param item Reference to the InnerBondInteraction object representing the interaction details.
   * @param cells Pointer to the cells or particles container.
   * @param ibpa Reference to the InnerBondParams accessor containing interaction parameters.
   * @param shps Pointer to the shapes array providing shape information for interactions.
   * @param dt Time increment for the simulation step.
   */
  template <typename TMPLC, typename TIBFPA, typename TMPLV>
  ONIKA_HOST_DEVICE_FUNC inline std::tuple<double, Vec3d, Vec3d, Vec3d> operator()(
      InnerBondInteraction& item, TMPLC* const __restrict__ cells, TMPLV* const __restrict__ gv, /* grid of vertices */
      TIBFPA& ibpa, const shape* const shps, const double dt) const {
    if (!item[attr::unbroken]) {
      constexpr Vec3d null = {0, 0, 0};
      return {0.0, null, null, null};
    }

    // particle i (id, cell id, particle position, sub vertex)
    const auto& pi = item.i();
    // particle j (id, cell id, particle position, sub vertex)
    const auto& pj = item.j();
    auto& celli = cells[pi.cell_];
    auto& cellj = cells[pj.cell_];

    assert(pi.p_ < celli.size());
    assert(pj.p_ < cellj.size());

    // === positions
    const Vec3d ri = get_r(celli, pi.p_);
    const Vec3d rj = get_r(cellj, pj.p_);

    // === vrot
    const Vec3d& vroti = celli[field::vrot][pi.p_];
    const Vec3d& vrotj = cellj[field::vrot][pj.p_];

    // === type (for shape lookup) and group (for contact parameters)
    const auto& typei = celli[field::type][pi.p_];
    const auto& typej = cellj[field::type][pj.p_];
    const auto& groupi = celli[field::group][pi.p_];
    const auto& groupj = cellj[field::group][pj.p_];

    // === vertex array
    const ParticleVertexView verticesi = {pi.p_, gv[pi.cell_]};
    const ParticleVertexView verticesj = {pj.p_, gv[pj.cell_]};

    // === homothety
    const double hi = celli[field::homothety][pi.p_];
    const double hj = cellj[field::homothety][pj.p_];

    // === shapes
    const shape& shpi = shps[typei];
    const shape& shpj = shps[typej];

    auto [contact, dn, n, contact_position] =
        detection_vertex_vertex(verticesi, hi, pi.sub_, &shpi, verticesj, hj, pj.sub_, &shpj);

    // === Contact Force parameters
    const InnerBondParams& ibp = ibpa(groupi, groupj);

    const Vec3d vi = get_v(celli, pi.p_, ri);
    const Vec3d vj = get_v(cellj, pj.p_, rj);
    const auto& mi = celli[field::mass][pi.p_];
    const auto& mj = cellj[field::mass][pj.p_];

    const double meff = compute_effective_mass(mi, mj);

    Vec3d fi;  // set by force_law_core
    force_law_core(dn, n, item[attr::dn0], item[attr::weight], dt, ibp, meff, item[attr::en], item[attr::tds],
                   item[attr::et], item[attr::friction], contact_position, ri, vi, fi, vroti,  // particle 1
                   rj, vj, vrotj);                                                             // particle nbh

    const Vec3d fn = fi - item[attr::friction];

    // === update particle informations
    auto& momi = celli[field::mom][pi.p_];
    auto& momj = cellj[field::mom][pj.p_];
    Vec3d f_i = fi;
    Vec3d m_i = compute_moments(contact_position, ri, fi, Vec3d{});
    Vec3d f_j = -fi;
    Vec3d m_j = compute_moments(contact_position, rj, -fi, Vec3d{});
    bool head_i = true;
    bool head_j = true;
    EXADEM_WAVE_SEGMENT_SUM(&celli[field::fx][pi.p_], f_i, m_i, head_i);  // MI250X/MI300A: sum over the wavefront
    EXADEM_WAVE_SEGMENT_SUM(&cellj[field::fx][pj.p_], f_j, m_j, head_j);  // MI250X/MI300A: sum over the wavefront

    // ==== Particle i
    if (head_i) {
      EXADEM_CU_ATOMIC_ADD(momi, m_i);
      EXADEM_CU_ATOMIC_ADD(celli[field::fx][pi.p_], f_i.x);
      EXADEM_CU_ATOMIC_ADD(celli[field::fy][pi.p_], f_i.y);
      EXADEM_CU_ATOMIC_ADD(celli[field::fz][pi.p_], f_i.z);
    }

    // ==== Particle j
    if (head_j) {
      EXADEM_CU_ATOMIC_ADD(momj, m_j);
      EXADEM_CU_ATOMIC_ADD(cellj[field::fx][pj.p_], f_j.x);
      EXADEM_CU_ATOMIC_ADD(cellj[field::fy][pj.p_], f_j.y);
      EXADEM_CU_ATOMIC_ADD(cellj[field::fz][pj.p_], f_j.z);
    }

    return {dn, contact_position, fn, item[attr::friction]};
  }
};
}  // namespace polyhedron
}  // namespace exaDEM

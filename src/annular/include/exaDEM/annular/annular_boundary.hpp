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
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include <onika/math/basic_types.h>
#include <onika/math/basic_types_operators.h>
#include <onika/math/quaternion.h>
#include <exanb/core/domain.h>
#include <exanb/core/grid_fields.h>
#include <exaDEM/basic_types.hpp>

namespace exaDEM {

/**
 * Angular periodic sector around an axis parallel to z through `center`, from the +x direction (angle 0) to
 * `angle`. The domain y-min plane must contain the axis: ghosts of the particles close to the `angle` edge are
 * rotated by -angle and land below y-min, i.e. in regular ghost cells. Contacts across the seam are computed once,
 * on the angle 0 side, and the ghost forces are sent back to their owners.
 */
struct AnnularBoundary {
  exanb::Vec3d center = {0, 0, 0};
  double angle = 0;                       // radians, in (0, pi]
  double sh = 0, ch = 1, sa = 0, ca = 1;  // sin/cos of angle/2 and of angle

  AnnularBoundary() = default;
  AnnularBoundary(const exanb::Vec3d& c, double a)
      : center(c), angle(a), sh(std::sin(0.5 * a)), ch(std::cos(0.5 * a)), sa(std::sin(a)), ca(std::cos(a)) {}

  // rotation about the axis by a (radians)
  struct Rotation {
    double c = 1, s = 0;
    exanb::Quaternion q = {1, 0, 0, 0};
    Rotation() = default;
    explicit Rotation(double a) : c(std::cos(a)), s(std::sin(a)), q{std::cos(0.5 * a), 0, 0, std::sin(0.5 * a)} {}

    exanb::Vec3d vec(const exanb::Vec3d& v) const { return {c * v.x - s * v.y, s * v.x + c * v.y, v.z}; }
    exanb::Quaternion quat(const exanb::Quaternion& o) const { return hamilton_product(q, o); }
    exanb::Mat3d mat(const exanb::Mat3d& m) const {
      const exanb::Mat3d M = {c, -s, 0, s, c, 0, 0, 0, 1};
      return M * m * transpose(M);
    }
  };

  exanb::Vec3d rotate_point(const Rotation& R, const exanb::Vec3d& r) const {
    const exanb::Vec3d d = R.vec(exanb::Vec3d{r.x - center.x, r.y - center.y, 0});
    return {d.x + center.x, d.y + center.y, r.z};
  }

  // on the `angle` side of the bisector
  bool above_bisector(const exanb::Vec3d& r) const { return -(r.x - center.x) * sh + (r.y - center.y) * ch > 0; }

  // +1: beyond the `angle` edge, -1: below the 0 edge, 0: inside the sector
  int side(const exanb::Vec3d& r) const {
    if (above_bisector(r)) {
      return -(r.x - center.x) * sa + (r.y - center.y) * ca > 0 ? 1 : 0;
    }
    return r.y < center.y ? -1 : 0;
  }

  std::string check(const exanb::Domain& domain) const {
    std::ostringstream err;
    if (!(angle > 0 && angle <= M_PI + 1e-12)) {
      err << "angle must be in (0,180] degrees. ";
    }
    if (domain.periodic_boundary_x() || domain.periodic_boundary_y() || domain.mirror_x_min() ||
        domain.mirror_x_max() || domain.mirror_y_min() || domain.mirror_y_max()) {
      err << "x and y must be neither periodic nor mirrored. ";
    }
    if (!domain.xform_is_identity()) {
      err << "the domain xform must be the identity. ";
    }
    const double tol = 1e-9 * std::max(1.0, domain.cell_size());
    if (std::abs(domain.origin().y - center.y) > tol) {
      err << "the domain y-min (" << domain.origin().y << ") must be the axis y (" << center.y
          << "), disable the domain extension. ";
    }
    return err.str();
  }
};

// marks the id of the annular ghosts so that pairs with them are never filtered by the id ordering of the
// neighbor search (the seam pairs exist on one side only), nor matched by update_interaction_ghost.
static constexpr uint64_t kAnnularGhostIdBit = uint64_t(1) << 62;

/**
 * Applies the rotation (and a z shift) to the fields of a particle tuple or of a cell.
 */
template <class TupleT>
inline void annular_transform_tuple(TupleT& tp, const AnnularBoundary& bc, const AnnularBoundary::Rotation& R,
                                    double dz) {
  using namespace exanb;
  auto rotate_xyz = [&](auto x, auto y, auto z) {
    const Vec3d v = R.vec(Vec3d{tp[x], tp[y], tp[z]});
    tp[x] = v.x;
    tp[y] = v.y;
    tp[z] = v.z;
  };
  const Vec3d r = bc.rotate_point(R, Vec3d{tp[field::rx], tp[field::ry], tp[field::rz]});
  tp[field::rx] = r.x;
  tp[field::ry] = r.y;
  tp[field::rz] = r.z + dz;
  rotate_xyz(field::vx, field::vy, field::vz);
  rotate_xyz(field::fx, field::fy, field::fz);
  tp[field::orient] = R.quat(tp[field::orient]);
  tp[field::vrot] = R.vec(tp[field::vrot]);
  tp[field::mom] = R.vec(tp[field::mom]);
  if constexpr (TupleT::has_field(field::arot)) {
    tp[field::arot] = R.vec(tp[field::arot]);
  }
  if constexpr (TupleT::has_field(field::stress)) {
    tp[field::stress] = R.mat(tp[field::stress]);
  }
}

/**
 * Communication scheme of the annular ghosts. For each partner, the particles to send are sorted by destination
 * cell (in the partner's grid); the receiver places each block of a destination cell at the given offset.
 */
struct AnnularGhostItem {
  uint32_t dst_cell;  // destination cell in the partner's grid
  uint32_t cell, p;   // source particle
  int8_t zshift;      // periodic z image
};

struct AnnularGhostPartner {
  std::vector<AnnularGhostItem> send;
  std::vector<uint32_t> recv_cell;       // destination ghost cell of each received block
  std::vector<uint32_t> recv_offset;     // position of the block in its cell
  std::vector<size_t> recv_first = {0};  // first particle of each block in the received buffer, + total
  size_t n_recv() const { return recv_first.back(); }
};

struct AnnularGhostCommScheme {
  AnnularBoundary bc;
  double lz = 0;  // domain extent along z (periodic images)
  std::vector<AnnularGhostPartner> partners;
  std::vector<std::pair<uint32_t, uint32_t>> ghost_cells;  // (cell, number of ghosts) to create
};

/**
 * Point to point exchange with every partner. recv[q] must be sized beforehand, except for the own rank whose
 * buffer is swapped with send[rank].
 */
template <class T>
inline void annular_exchange(MPI_Comm comm, int tag, std::vector<std::vector<T>>& send,
                             std::vector<std::vector<T>>& recv) {
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  std::vector<MPI_Request> requests;
  for (int q = 0; q < int(send.size()); q++) {
    if (q == rank) {
      std::swap(recv[q], send[q]);
      continue;
    }
    if (!recv[q].empty()) {
      MPI_Irecv(recv[q].data(), recv[q].size() * sizeof(T), MPI_BYTE, q, tag, comm, &requests.emplace_back());
    }
    if (!send[q].empty()) {
      MPI_Isend(send[q].data(), send[q].size() * sizeof(T), MPI_BYTE, q, tag, comm, &requests.emplace_back());
    }
  }
  MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE);
}

}  // namespace exaDEM

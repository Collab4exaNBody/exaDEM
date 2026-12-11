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
#include <onika/math/basic_types.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>

#include <exaDEM/drivers.hpp>

namespace exaDEM {
using namespace onika::scg;

/**
 * @brief Returns 1 if the driver moved further than sqrt(r2_) since its backup, 0 otherwise.
 */
struct DriverDisplOver {
  const double r2_;        ///< Squared distance
  Drivers& bcpd_;          ///< Backup drivers
  const size_t bd_idx_;    ///< Backup driver index
  Driver_params& motion_;  ///< Driver Motion reference

  inline int operator()(exaDEM::Cylinder& a) {
    return 0;  // WARNING should not move
  }

  inline int operator()(exaDEM::Surface& a) {
    exaDEM::Surface& b = bcpd_.get_typed_driver<exaDEM::Surface>(bd_idx_);
    Vec3d d = a.fields_.center_proj_ - b.fields_.center_proj_;

    if (b.motion_type_ == PENDULUM_MOTION) {
      // Utility function: compute the intersection between a line and a plane
      auto intersect_line_plane = [](const Vec3d& plane_point,   // A point lying on the plane (pendulum anchor)
                                     const Vec3d& plane_normal,  // Plane normal vector
                                     const Vec3d& line_point,    // Starting point of the line (initial
                                                                 // pendulum position)
                                     const Vec3d& line_dir       // Direction vector of the line
                                     ) -> Vec3d {
        // Ensure the line is not parallel to the plane
        assert(std::abs(dot(plane_normal, line_dir)) >= 1e-12);
        // Vector from line_point to plane_point
        Vec3d delta = plane_point - line_point;
        // Scalar parameter t of the intersection
        double t = dot(delta, plane_normal) / dot(line_dir, plane_normal);
        // Intersection point
        return line_point + t * line_dir;
      };

      // Project the initial pendulum positions onto their respective planes
      Vec3d proj_a = intersect_line_plane(motion_.pendulum_anchor_point_, a.fields_.normal_,
                                          motion_.pendulum_initial_position_, motion_.pendulum_direction());
      Vec3d proj_b = intersect_line_plane(motion_.pendulum_anchor_point_, b.fields_.normal_,
                                          motion_.pendulum_initial_position_, motion_.pendulum_direction());
      d = proj_b - proj_a;
    }

    if (dot(d, d) >= r2_) {
      return 1;
    } else {
      return 0;
    }
  }

  inline int operator()(exaDEM::Ball& a) {
    exaDEM::Ball& b = bcpd_.get_typed_driver<exaDEM::Ball>(bd_idx_);
    Vec3d d = a.fields_.center_ - b.fields_.center_;
    if (is_compressive(a.motion_type_)) {
      if (dot(d, d) >= 1e-12) {
        color_log::error("driver_displ_over", "Ball with compressive motion type should not move");
      }
      double r_diff = a.fields_.radius_ - b.fields_.radius_;
      if (r_diff * r_diff >= r2_) {
        return 1;
      } else {
        return 0;
      }
    }

    if (dot(d, d) >= r2_) {
      return 1;
    } else {
      return 0;
    }
  }

  inline int operator()(exaDEM::RShapeDriver& a) {
    const exaDEM::RShapeDriver& b = bcpd_.get_typed_driver<exaDEM::RShapeDriver>(bd_idx_);
    const Vec3d& ca = a.fields_.center_;
    const Vec3d& cb = b.fields_.center_;
    const Quaternion& qa = a.fields_.quat_;
    const Quaternion& qb = b.fields_.quat_;

    // Early out: |(ca - cb) + (Ra - Rb) v| <= |ca - cb| + 2 sin(theta / 2) |v|, theta angle of qa * conj(qb)
    const Quaternion dq = qa * get_conjugated(qb);
    const double sin_half_theta = std::sqrt(dq.x * dq.x + dq.y * dq.y + dq.z * dq.z);
    const double max_displ = norm(ca - cb) + 2.0 * sin_half_theta * a.max_vertex_norm_;
    if (max_displ * max_displ < r2_) {
      return 0;
    }
    if (sin_half_theta == 0.0) {
      return 1;  // pure translation: the bound is exact
    }

    // Exact check on vertices
    const Vec3d* __restrict__ vertices = onika::cuda::vector_data(a.shp_.vertices_);
    const int64_t size = a.shp_.get_number_of_vertices();
    int over = 0;
#pragma omp parallel for reduction(max : over)
    for (int64_t i = 0; i < size; i++) {
      const Vec3d d = (ca + qa * vertices[i]) - (cb + qb * vertices[i]);
      if (dot(d, d) >= r2_) {
        over = 1;
      }
    }
    return over;
  }
};

class DriverDisplacementOver : public OperatorNode {
  // -----------------------------------------------
  // -----------------------------------------------
  ADD_SLOT(MPI_Comm, mpi, INPUT, MPI_COMM_WORLD);
  ADD_SLOT(double, threshold, INPUT, 0.0);
  ADD_SLOT(bool, result, OUTPUT);
  ADD_SLOT(Drivers, drivers, INPUT, REQUIRED, DocString{"List of Drivers"});
  ADD_SLOT(Drivers, backup_drvs, INPUT, REQUIRED, DocString{"List of backup Drivers"});

 public:
  // -----------------------------------------------
  // -----------------------------------------------
  inline std::string documentation() const final {
    return R"EOF(
         Compute the distance between each particle in grid input and it's backup position in backup_dem input.
         sets result output to true if at least one particle has moved further than threshold.
      )EOF";
  }

  // -----------------------------------------------
  // -----------------------------------------------
  inline void execute() final {
    MPI_Comm comm = *mpi;
    const double max_dist = *threshold;
    const double max_dist2 = max_dist * max_dist;

    int local_drivers_displ(0), global_drivers_displ(0);

    Drivers& drvs = *drivers;
    size_t size = drvs.get_size();
    if (size == 0) {
      *result = false;
      return;
    }

    // all drivers are stationary, they cannot have moved since the backup
    if (drvs.is_stationary()) {
      *result = false;
      return;
    }

    // get backup
    Drivers& bcpd_ = *backup_drvs;
    size_t bcpd_size = bcpd_.get_size();

    for (size_t i = 0; i < bcpd_size && local_drivers_displ == 0; i++) {
      if (drvs.type(i) == DRIVER_TYPE::UNDEFINED) {
        continue;
      }
      DriverDisplOver func = {max_dist2, bcpd_, i, drvs.get_motion(i)};
      local_drivers_displ += drvs.apply(i, func);
    }

    MPI_Allreduce(&local_drivers_displ, &(global_drivers_displ), 1, MPI_INT, MPI_SUM, comm);
    *result = (global_drivers_displ > 0);
  }
};

// === register factories ===
ONIKA_AUTORUN_INIT(driver_displ_over) {
  OperatorNodeFactory::instance()->register_factory("driver_displ_over", make_simple_operator<DriverDisplacementOver>);
}
}  // namespace exaDEM

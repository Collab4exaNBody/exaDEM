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

#include <cmath>
#include <exaDEM/shape.hpp>
#include <exaDEM/basic_type.hpp>

namespace exaDEM {
namespace basic_shape {
/**
 * @brief Return a shape of a rice grain.
 * @param name Shape name.
 * @param length Rice length
 * @param minkowski Minkowski radius
 */
inline shape create_rice(const std::string& name, double length, double minkowski) {
  // rename
  const double c = length;
  const double r = minkowski;
  const double pi = M_PI;
  shape shp;
  shp.name_ = name;
  shp.set_radius(r);

  // ---------- Volume ----------
  const double v_cyl = pi * r * r * c;
  const double v_sph = (4.0 / 3.0) * pi * r * r * r;
  shp.volume_ = v_cyl + v_sph;

  // ---------- Normalized Inertia (I/m) ----------
  // Calculated in the local frame where the tube is aligned along the X-axis.
  // We use the decomposition: total_inertia = inertia_cylinder + inertia_sphere
  const double inv_v_tot = 1.0 / shp.compute_volume();

  // X-axis: Rolling (sum of axial inertias)
  double Ix_m = (v_cyl * 0.5 * r * r + v_sph * 0.4 * r * r) * inv_v_tot;

  // Y & Z axes: Tumbling. The two hemispheres form a ball whose points are shifted by c/2 along X:
  // int (c/2 + |x|)^2 = v_sph c^2 / 4 + c int |x| + int x^2, with int |x| = pi r^4 / 2 over the ball.
  double Iy_cyl = v_cyl * ((c * c / 12.0) + (r * r / 4.0));
  double Iy_sph = v_sph * ((0.4 * r * r) + (0.25 * c * c)) + 0.5 * c * pi * r * r * r * r;
  double Iy_m = (Iy_cyl + Iy_sph) * inv_v_tot;

  // Final normalized inertia vector
  shp.inertia_on_mass_ = {Ix_m, Iy_m, Iy_m};

  shp.add_vertex({-0.5, 0, 0});  // v0
  shp.add_vertex({0.5, 0, 0});   // v1

  auto func = [c](Vec3d& v) -> void { v *= c; };

  shp.for_all_vertices(func);
  shp.add_edge(0, 1);

  shp.finalize();
  return shp;
}
}  // namespace basic_shape
}  // namespace exaDEM

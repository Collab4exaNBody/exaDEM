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
 * @brief Return a shape of a sphere.
 * @param name Shape name.
 * @param minkowski Minkowski radius
 */
shape create_sphere(std::string name, double minkowski) {
  // rename
  const double r = minkowski;
  const double pi = M_PI;
  shape shp;
  shp.name_ = name;
  shp.set_radius(r);

  // ---------- Volume ----------
  shp.volume_ = 4.0 / 3.0 * pi * r * r * r;

  // ---------- I / m ----------
  shp.inertia_on_mass_ = 0.4 * r * r * Vec3d{1, 1, 1};  // solid sphere: 2/5 r^2

  shp.add_vertex({0., 0., 0.});  // v0

  shp.obb_ = build_obb_from_shape(shp);
  shp.pre_compute_obb_edges(Vec3d{0, 0, 0}, Quaternion{1, 0, 0, 0});
  shp.pre_compute_obb_faces(Vec3d{0, 0, 0}, Quaternion{1, 0, 0, 0});
  return shp;
}
}  // namespace basic_shape
}  // namespace exaDEM

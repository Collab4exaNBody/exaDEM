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
 * @brief Return a shape of a cuboïde.
 * @param name Shape name.
 * @param length Cube length
 * @param minkowski Minkowski radius
 */
inline shape create_cube(const std::string& name, double length, double minkowski) {
  // rename
  const double c = length;
  const double r = minkowski;
  const double pi = M_PI;
  shape shp;
  shp.name_ = name;
  shp.set_radius(r);

  // ---------- Volume ----------
  shp.volume_ = c * c * c + 6.0 * c * c * r + 3.0 * pi * r * r * c + (4.0 / 3.0) * pi * r * r * r;

  // ---------- Inertia around z, int (x^2 + y^2) dV, for a unit density ----------
  // Core cube
  double I = std::pow(c, 5) / 6.0;

  // Faces: 2 slabs c x c x r normal to z, 4 slabs c x c x r around z
  I += 2.0 * r * std::pow(c, 4) / 6.0;
  I += 4.0 * (c * c * (std::pow(0.5 * c + r, 3) - std::pow(0.5 * c, 3)) / 3.0 + r * std::pow(c, 4) / 12.0);

  // Edges: 12 quarter cylinders. Grouped by direction, they form full cylinders of radius r and length c,
  // each point being shifted by c/2 per axis normal to the edge.
  const double r3 = r * r * r, r4 = r3 * r;
  I += c * (0.5 * pi * r * r * c * c + (8.0 / 3.0) * c * r3 + 0.5 * pi * r4);  // 4 edges along z
  I += 2.0 * (pi * r * r * c * c * c / 12.0 +
              c * (0.25 * pi * r * r * c * c + (4.0 / 3.0) * c * r3 + 0.25 * pi * r4));  // 8 edges along x and y

  // Vertices: 8 ball eighths, forming a ball shifted by c/2 per axis
  I += (2.0 / 3.0) * pi * r3 * c * c + pi * c * r4 + (8.0 / 15.0) * pi * r4 * r;

  // ---------- I / m ----------
  shp.inertia_on_mass_ = I / shp.compute_volume() * Vec3d{1, 1, 1};

  shp.add_vertex({-0.5, -0.5, -0.5});  // v0
  shp.add_vertex({0.5, -0.5, -0.5});   // v1
  shp.add_vertex({0.5, 0.5, -0.5});    // v2
  shp.add_vertex({-0.5, 0.5, -0.5});   // v3
  shp.add_vertex({-0.5, -0.5, 0.5});   // v4
  shp.add_vertex({0.5, -0.5, 0.5});    // v5
  shp.add_vertex({0.5, 0.5, 0.5});     // v6
  shp.add_vertex({-0.5, 0.5, 0.5});    // v7

  auto func = [c](Vec3d& v) -> void { v *= c; };
  shp.for_all_vertices(func);

  shp.add_edge(0, 1);  // below
  shp.add_edge(1, 2);  // below
  shp.add_edge(2, 3);  // below
  shp.add_edge(3, 0);  // below
  shp.add_edge(4, 5);  // above
  shp.add_edge(5, 6);  // above
  shp.add_edge(6, 7);  // above
  shp.add_edge(7, 4);  // above
  shp.add_edge(0, 4);
  shp.add_edge(1, 5);
  shp.add_edge(2, 6);
  shp.add_edge(3, 7);

  shp.add_face({3, 2, 1, 0});
  shp.add_face({4, 5, 6, 7});
  shp.add_face({0, 1, 5, 4});
  shp.add_face({2, 3, 7, 6});
  shp.add_face({4, 7, 3, 0});
  shp.add_face({1, 2, 6, 5});
  shp.compute_offset_faces();
  shp.finalize();
  return shp;
}
}  // namespace basic_shape
}  // namespace exaDEM

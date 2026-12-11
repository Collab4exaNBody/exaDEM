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

#include <onika/math/basic_types.h>
#include <onika/math/basic_types_operators.h>
#include <onika/math/math_utils.h>

#include <span>

#include "OBB.hpp"

namespace exaDEM {
/**
 * @brief Covariance matrix of a point cloud.
 * @param for_each_point Callable such that for_each_point(f) calls f(const Vec3d&) on every point.
 */
template <class ForEachPoint>
inline exanb::Mat3d covariance_matrix(ForEachPoint&& for_each_point) {
  exanb::Vec3d mu{0.0, 0.0, 0.0};
  size_t n = 0;
  for_each_point([&](const exanb::Vec3d& p) {
    mu += p;
    n++;
  });
  exanb::Mat3d C;
  if (n == 0) {
    return C;
  }
  mu /= double(n);

  double cxx = 0.0, cxy = 0.0, cxz = 0.0, cyy = 0.0, cyz = 0.0, czz = 0.0;
  for_each_point([&](const exanb::Vec3d& p) {
    const exanb::Vec3d d = p - mu;
    cxx += d.x * d.x;
    cxy += d.x * d.y;
    cxz += d.x * d.z;
    cyy += d.y * d.y;
    cyz += d.y * d.z;
    czz += d.z * d.z;
  });
  C.m11 = cxx;
  C.m12 = cxy;
  C.m13 = cxz;
  C.m21 = cxy;
  C.m22 = cyy;
  C.m23 = cyz;
  C.m31 = cxz;
  C.m32 = cyz;
  C.m33 = czz;
  return C;
}

/**
 * @brief OBB of a point cloud, oriented along the principal axes of its covariance, enlarged by radius.
 * @param for_each_point Callable such that for_each_point(f) calls f(const Vec3d&) on every point.
 */
template <class ForEachPoint>
inline OBB fit_obb(ForEachPoint&& for_each_point, double radius) {
  const exanb::Mat3d C = covariance_matrix(for_each_point);
  exanb::Vec3d eigvec[3];
  double eigval[3];
  exanb::symmetric_matrix_eigensystem(C, eigvec, eigval);

  // order does not matter here, only orthonormality does
  const exanb::Vec3d r = eigvec[0] / exanb::norm(eigvec[0]);
  const exanb::Vec3d u = eigvec[1] / exanb::norm(eigvec[1]);
  const exanb::Vec3d f = eigvec[2] / exanb::norm(eigvec[2]);

  exanb::Vec3d minim{1e20, 1e20, 1e20}, maxim{-1e20, -1e20, -1e20};
  for_each_point([&](const exanb::Vec3d& p) {
    const exanb::Vec3d q{exanb::dot(r, p), exanb::dot(u, p), exanb::dot(f, p)};
    minim = {std::min(minim.x, q.x), std::min(minim.y, q.y), std::min(minim.z, q.z)};
    maxim = {std::max(maxim.x, q.x), std::max(maxim.y, q.y), std::max(maxim.z, q.z)};
  });

  OBB obb;
  const exanb::Vec3d half_sum = 0.5 * (maxim + minim);
  obb.center = r * half_sum.x + u * half_sum.y + f * half_sum.z;
  obb.e1 = r;
  obb.e2 = u;
  obb.e3 = f;
  obb.extent = 0.5 * (maxim - minim);
  obb.enlarge(radius);  // Minkowski radius
  return obb;
}

/// @brief OBB of a set of points, enlarged by radius.
inline OBB build_OBB(std::span<const exanb::Vec3d> points, double radius) {
  return fit_obb(
      [points](auto&& f) {
        for (const auto& p : points) {
          f(p);
        }
      },
      radius);
}
}  // namespace exaDEM

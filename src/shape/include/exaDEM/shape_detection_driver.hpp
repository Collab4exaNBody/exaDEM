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

#include <exaDEM/shape.hpp>
#include <exaDEM/basic_type.hpp>

#include <tuple>

namespace exaDEM {
/**
 * @brief Filters the vertex i (vertexes[i], shape shpi at homothety hi) against a driver.
 */
template <typename Driver, typename VertexType>
ONIKA_HOST_DEVICE_FUNC inline bool filter_vertex_driver(Driver& driver, const double rcut, const VertexType& vertexes,
                                                        const double hi, const int i, const shape* shpi) {
  return driver.filter(rcut + shpi->minkowski(hi), vertexes[i]);
}

/**
 * @brief Detects the contact between the vertex i (vertexes[i], shape shpi at homothety hi) and a driver.
 */
template <typename Driver, typename VertexType>
ONIKA_HOST_DEVICE_FUNC inline std::tuple<bool, double, Vec3d, Vec3d> detector_vertex_driver(
    Driver& driver, const VertexType& vertexes, const double hi, const int i, const shape* shpi) {
  return driver.detector(shpi->minkowski(hi), vertexes[i]);
}

/**
 * @brief Detects the contact between a sphere (position, radius) and a driver.
 */
template <typename Driver>
ONIKA_HOST_DEVICE_FUNC inline std::tuple<bool, double, Vec3d, Vec3d> detector_vertex_driver(Driver& driver,
                                                                                            const Vec3d& position,
                                                                                            const double radius) {
  return driver.detector(radius, position);
}
}  // namespace exaDEM

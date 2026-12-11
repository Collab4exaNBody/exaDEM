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
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <exaDEM/driver_params.hpp>
#include <exaDEM/basic_type.hpp>

namespace YAML {
inline bool check_error(const Node& node, std::string item) {
  if (!node[item]) {
    color_log::error("Driver::check_error", item + " is missing.", false);
    return false;
  }
  return true;
}

inline bool check(const Node& node, std::string item) {
  if (!node[item]) {
    return false;
  }
  return true;
}
}  // namespace YAML

namespace exaDEM {
/**
 * @brief Enumeration representing different types of drivers in the exaDEM simulation.
 */
enum DRIVER_TYPE {
  CYLINDER = 0, /**< Cylinder driver type. */
  SURFACE = 1,  /**< Surface driver type. */
  BALL = 2,     /**< Ball driver type. */
  RSHAPE = 3,   /**< R-shape driver type. */
  UNDEFINED = 4 /**< Undefined driver type. */
};

constexpr size_t DRIVER_TYPE_SIZE = DRIVER_TYPE::UNDEFINED; /**< Size of the driver type enum. */

/**
 * @brief Converts a DRIVER_TYPE enum value to its corresponding string representation.
 * @param type The DRIVER_TYPE enum value.
 * @return The string representation of the DRIVER_TYPE.
 */
inline std::string print(DRIVER_TYPE type) {
  switch (type) {
    case DRIVER_TYPE::CYLINDER:
      return "Cylinder";
    case DRIVER_TYPE::SURFACE:
      return "Surface";
    case DRIVER_TYPE::BALL:
      return "Ball";
    case DRIVER_TYPE::RSHAPE:
      return "RShapeDriver";
    case DRIVER_TYPE::UNDEFINED:
      return "Undefined Driver";
    default:
      return "Undefined Driver";
  }
}

constexpr unsigned int str2int(const char* str, int h = 0) {
  return !str[h] ? 5381 : (str2int(str, h + 1) * 33) ^ str[h];
}

/**
 * @brief Converts a string representation of a driver type to its corresponding DRIVER_TYPE enum value.
 * @param driver_name The name of the driver as a string.
 * @return The corresponding DRIVER_TYPE enum value.
 */
inline DRIVER_TYPE get_type(std::string driver_name) {
  switch (str2int(driver_name.c_str())) {
    case str2int("CYLINDER"):
      return DRIVER_TYPE::CYLINDER;
    case str2int("SURFACE"):
      return DRIVER_TYPE::SURFACE;
    case str2int("BALL"):
      return DRIVER_TYPE::BALL;
    case str2int("RSHAPE"):
      return DRIVER_TYPE::RSHAPE;
    default:
      color_log::error("get_type", "No driver " + driver_name + " found. Use: CYLINDER, SURFACE, BALL or RSHAPE.",
                       false);
      std::abort();
  }
}

struct Cylinder;
struct Surface;
struct Ball;
struct RShapeDriver;

/** @brief Driver types, in the DRIVER_TYPE order. */
using DriverTypes = std::tuple<Cylinder, Surface, Ball, RShapeDriver>;
static_assert(std::tuple_size_v<DriverTypes> == DRIVER_TYPE_SIZE);

/**
 * @brief DRIVER_TYPE of a driver type T (UNDEFINED if T is not a driver type).
 */
template <typename T, size_t N = 0>
constexpr DRIVER_TYPE get_type() {
  if constexpr (N == DRIVER_TYPE_SIZE) {
    return DRIVER_TYPE::UNDEFINED;
  } else if constexpr (std::is_same_v<std::remove_cv_t<T>, std::tuple_element_t<N, DriverTypes>>) {
    return DRIVER_TYPE(N);
  } else {
    return get_type<T, N + 1>();
  }
}

/**
 * @brief Writes a driver as a YAML list entry: header line (e.g. "register_ball:" or "type: BALL"), id,
 * optional extra lines, state (DriverT::dump_state) and motion parameters.
 * @param indent Indentation of the entry keys (5 for register_*: operators, 4 for drivers: storage files).
 */
template <class DriverT, class ExtraT>
inline void dump_driver(const DriverT& drv, const std::string& header, int indent, const Driver_params& motion, int id,
                        std::stringstream& stream, ExtraT&& extra) {
  const std::string pad(indent, ' ');
  stream << "  - " << header << std::endl;
  stream << pad << "id: " << id << std::endl;
  extra(pad);
  stream << pad << "state: ";
  drv.dump_state(stream);
  stream << std::endl;
  motion.dump_driver_params(drv.motion_type_, stream, indent);
}

template <class DriverT>
inline void dump_driver(const DriverT& drv, const std::string& header, int indent, const Driver_params& motion, int id,
                        std::stringstream& stream) {
  dump_driver(drv, header, indent, motion, id, stream, [](const std::string&) {});
}

template <typename DriverT>
struct DriverProperty {
  static constexpr bool use_moment = false;
  static constexpr bool use_quaternion = false;
};
}  // namespace exaDEM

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

#include <exanb/core/particle_type_id.h>

#include <algorithm>
#include <string>
#include <vector>

#include <exaDEM/color_log.hpp>
#include <exaDEM/drivers.hpp>

// Helpers shared by the operators reading the contact parameters lists (multimat_cp.cpp, hertz_cp.cpp).
namespace exaDEM::multimat_input {

/** Stops if the optional list `slot` is defined with a size different from n. */
template <typename SlotT>
inline void check_size(SlotT& slot, size_t n, const std::string& name, const std::string& operator_name) {
  if (slot.has_value() && slot->size() != n) {
    color_log::error(operator_name, "The length of the field \"" + name +
                                        "\" does not match the size of the other fields: " + std::to_string(n) +
                                        " expected, " + std::to_string(slot->size()) + " given.");
  }
}

/** Stops if the list `slot` is missing, or if its size is different from n. */
template <typename SlotT>
inline void check_required(SlotT& slot, size_t n, const std::string& name, const std::string& operator_name) {
  if (!slot.has_value()) {
    color_log::error(operator_name, "\"" + name + "\" is required with the list of pairs.");
  }
  check_size(slot, n, name, operator_name);
}

/** Value p of the optional list `slot`, or default_value if the list is not defined. */
template <typename SlotT>
inline double value_or(SlotT& slot, size_t p, double default_value = 0.0) {
  return slot.has_value() ? (*slot)[p] : default_value;
}

/** max(group1, group2) + 1 */
inline uint32_t number_of_groups(const std::vector<uint32_t>& group1, const std::vector<uint32_t>& group2) {
  uint32_t max_group = 0;
  for (auto g : group1) max_group = std::max(max_group, g);
  for (auto g : group2) max_group = std::max(max_group, g);
  return max_group + 1;
}

/** Name -> index of every driver. Names are unique, even for drivers built from the same shape. */
inline exanb::ParticleTypeMap make_driver_map(Drivers& drvs) {
  exanb::ParticleTypeMap driver_map;
  for (int i = 0; i < int(drvs.get_size()); i++) {
    const auto driver_type = drvs.type(i);
    std::string name = (driver_type == DRIVER_TYPE::RSHAPE) ? drvs.get_typed_driver<RShapeDriver>(i).shp_.name_
                                                             : print(driver_type) + "_" + std::to_string(i);
    while (driver_map.count(name) > 0) name += "_" + std::to_string(i);
    driver_map[name] = i;
  }
  return driver_map;
}

/** Stops if a driver index is out of range or refers to an undefined driver. */
inline void check_driver_ids(const std::vector<int>& driver_ids, Drivers& drvs, const std::string& operator_name) {
  for (auto did : driver_ids) {
    if (did < 0 || did >= int(drvs.get_size())) {
      color_log::error(operator_name, "driver id: " + std::to_string(did) +
                                          " is out of range of the driver list: " + std::to_string(drvs.get_size()));
    }
    if (drvs.type(did) == DRIVER_TYPE::UNDEFINED) {
      color_log::error(operator_name, "The driver type is undefined for id: " + std::to_string(did));
    }
  }
}
}  // namespace exaDEM::multimat_input

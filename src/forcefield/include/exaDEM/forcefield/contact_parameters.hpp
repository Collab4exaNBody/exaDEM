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

#include <onika/physics/units.h>
#include <onika/string_utils.h>
#include <yaml-cpp/yaml.h>

#include <exaDEM/color_log.hpp>

namespace exaDEM {
using onika::lout;
/**
 * @struct ContactParams
 * @brief Encapsulates contact mechanics parameters for a contact interaction model.
 */
struct ContactParams {
  double kn_ = 0; /**< Normal stiffness coefficient (force per unit displacement in the normal direction). */
  double kt_ = 0; /**< Tangential stiffness coefficient (force per unit displacement in the tangential direction). */
  double kr_ = 0; /**< Rotational stiffness coefficient (torque per unit angular displacement). */
  double mu_ = 0; /**< Friction coefficient (Coulomb friction model). */
  double damp_rate_ = 0; /**< Damping rate for contact interaction (controls dissipation). */
  double fc_ = 0;        /**< Cohesive force threshold (e.g., for bonded contacts). */
  double dncut_ = 0;     /**< Distance cutoff below which contact is considered active for cohesion force. */
  double gamma_ = 0;     /**< Adhesion energie per unit of surface (default is 0). */
};

/**
 * @brief Equality operator for comparing two ContactParams instances.
 *
 * @param a First ContactParams instance.
 * @param b Second ContactParams instance.
 * @return true if all fields of both instances are equal; false otherwise.
 */
inline bool operator==(const ContactParams& a, const ContactParams& b) {
  return (a.dncut_ == b.dncut_) && (a.kn_ == b.kn_) && (a.kt_ == b.kt_) && (a.kr_ == b.kr_) && (a.mu_ == b.mu_) &&
         (a.fc_ == b.fc_) && (a.damp_rate_ == b.damp_rate_) && (a.gamma_ == b.gamma_);
}

/** Warns (once) that kr has no effect when the rolling moment is not compiled (EXADEM_ROLLING_MOMENT). */
inline void warn_if_kr_ignored([[maybe_unused]] double kr, [[maybe_unused]] const std::string& where) {
#ifndef EXADEM_ROLLING_MOMENT
  static bool warned = false;
  if (kr > 0.0 && !warned) {
    color_log::warning(where,
                       "kr > 0 is ignored: the rolling moment is disabled (compile with -DEXADEM_ROLLING_MOMENT).");
    warned = true;
  }
#endif
}

/** Prints a warning for each non-physical value. */
inline void check_values(const ContactParams& p, const std::string& where) {
  auto warn_if = [&where](bool c, const std::string& msg) {
    if (c) color_log::warning(where, msg);
  };
  warn_if(p.kn_ <= 0.0, "kn <= 0: no normal repulsion.");
  warn_if(p.kt_ < 0.0 || p.kr_ < 0.0, "kt or kr is negative.");
  warn_if(p.mu_ < 0.0, "mu is negative.");
  warn_if(p.damp_rate_ < 0.0, "damp_rate is negative.");
  warn_if(p.fc_ < 0.0 || p.dncut_ < 0.0 || p.gamma_ < 0.0, "fc, dncut or gamma is negative.");
  warn_if(p.fc_ > 0.0 && p.dncut_ <= 0.0, "fc > 0 requires dncut > 0 (the cohesive law divides by dncut).");
  warn_if_kr_ignored(p.kr_, where);
}

/**
 * @brief Displays the header for a parameter table.
 */
template <typename CPT>
inline void display_header();

/**
 * @brief Displays the footer or closing line for a parameter table.
 */
template <typename CPT>
inline void display_end_table();

/**
 * @brief Displays a formatted header line for a table of ContactParams entries.
 */
template <>
inline void display_header<ContactParams>() {
  lout << std::endl;
  lout << "============================================================================================================"
          "==================="
       << std::endl;
  lout << "|        typeA |        typeB |        kn |        kt |        kr |        mu |        fc |  damprate |    "
          "dncut  |    gamma  |"
       << std::endl;
  lout << "------------------------------------------------------------------------------------------------------------"
          "-------------------"
       << std::endl;
}

/**
 * @brief Displays a formatted footer line for a table of ContactParams entries.
 */
template <>
inline void display_end_table<ContactParams>() {
  lout << "============================================================================================================"
          "======="
       << std::endl;
}

/**
 * @brief Formats the contact parameters into a single table row string.
 */
inline std::string display(ContactParams& params) {
  std::string line =
      onika::format_string(" %.3e | %.3e | %.3e | %.3e | %.3e | %.3e | %.3e | %.3e |", params.kn_, params.kt_,
                           params.kr_, params.mu_, params.fc_, params.damp_rate_, params.dncut_, params.gamma_);
  return line;
}

/**
 * @brief Displays a full formatted line in the contact parameters table.
 *
 * @param typeA Identifier for the first type (e.g., material A).
 * @param typeB Identifier for the second type (e.g., material B).
 * @param params Reference to the ContactParams instance to display.
 */
inline void display_multimat(std::string typeA, std::string typeB, ContactParams& params) {
  std::string line_types = onika::format_string("| %12s | %12s |", typeA, typeB);
  std::string line_params = display(params);
  lout << line_types << line_params << std::endl;
}

}  // namespace exaDEM

// Yaml conversion operators, allows to read potential parameters from config file
namespace YAML {
using exaDEM::ContactParams;
using exanb::lerr;
using onika::physics::Quantity;

template <>
struct convert<ContactParams> {
  static bool decode(const Node& node, ContactParams& v) {
    v = ContactParams{};  // initializes defaults values
    if (!node.IsMap()) {
      return false;
    }
    if (node["dncut"]) {
      v.dncut_ = node["dncut"].as<Quantity>().convert();
    }
    if (node["fc"]) {
      v.fc_ = node["fc"].as<Quantity>().convert();
    }

    if (!node["kn"]) {
      lerr << "kn is missing\n";
      return false;
    }
    if (!node["kt"]) {
      lerr << "kt is missing\n";
      return false;
    }
    if (!node["mu"]) {
      lerr << "mu is missing\n";
      return false;
    }
    if (!node["damp_rate"]) {
      lerr << "damp_rate is missing\n";
      return false;
    }

    if (node["gamma"]) {
      v.gamma_ = node["gamma"].as<Quantity>().convert();
    }

    v.kn_ = node["kn"].as<Quantity>().convert();
    v.kt_ = node["kt"].as<Quantity>().convert();
    if (node["kr"]) {
      v.kr_ = node["kr"].as<Quantity>().convert();
    }
    v.mu_ = node["mu"].as<Quantity>().convert();
    v.damp_rate_ = node["damp_rate"].as<Quantity>().convert();
    exaDEM::check_values(v, "ContactParams");
    return true;
  }
};
}  // namespace YAML
